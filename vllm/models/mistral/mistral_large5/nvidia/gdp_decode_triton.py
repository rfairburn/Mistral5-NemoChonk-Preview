# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Triton decode/verify kernel for Gated DeltaProduct (GDP)."""

from __future__ import annotations

import functools
import math

import torch

from vllm.triton_utils import tl, triton


@functools.lru_cache(maxsize=8)
def _device_sm_count(device_index: int) -> int:
    """Cache SM count per CUDA device to avoid property lookups in hot paths."""
    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def _select_gdp_decode_config(
    v_dim: int,
    num_seqs: int,
    hv: int,
    sm_count: int = 0,
) -> tuple[int, int, int]:
    """Select (BV, num_warps, num_stages) without runtime autotune state copies."""
    if v_dim < 16:
        return 16, 1, 2
    if num_seqs * hv > 256 and v_dim >= 32:
        return 32, 2, 2
    # On high-SM GPUs (e.g. SM80/SM90/SM100/SM120), BV=16 can leave SMs idle at
    # small decode batch sizes; BV=8 doubles block count and shrinks state regs.
    if (
        sm_count > 0
        and v_dim >= 64
        and v_dim % 8 == 0
        and num_seqs * hv * (v_dim // 16) < sm_count
    ):
        return 8, 1, 2
    return 16, 1, 2


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "IS_SPEC_DECODING": lambda args: args["num_accepted_tokens"] is not None,
    }
)
@triton.jit(do_not_specialize=["N", "T_max", "decay_lower_bound", "scale"])
def fused_recurrent_gdp_decode_kernel(
    q,
    k,
    v,
    decay_or_g,
    beta_or_logits,
    a_log,
    dt_bias,
    o,
    ssm_state,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    scale,
    decay_lower_bound,
    N: tl.int64,
    T_max: tl.int64,
    stride_q_tok: tl.int64,
    stride_q_h: tl.int64,
    stride_k_tok: tl.int64,
    stride_k_h: tl.int64,
    stride_k_u: tl.int64,
    stride_v_tok: tl.int64,
    stride_v_hv: tl.int64,
    stride_v_u: tl.int64,
    stride_g_tok: tl.int64,
    stride_g_hv: tl.int64,
    stride_b_tok: tl.int64,
    stride_b_hv: tl.int64,
    stride_b_u: tl.int64,
    stride_o_tok: tl.int64,
    stride_o_hv: tl.int64,
    stride_state_slot: tl.int64,
    stride_state_hv: tl.int64,
    stride_state_v: tl.int64,
    stride_si_seq: tl.int64,
    stride_si_tok: tl.int64,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
    FUSE_GATES: tl.constexpr,
    HAS_DECAY_LOWER_BOUND: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
) -> None:
    i_v = tl.program_id(0).to(tl.int64)
    i_nh = tl.program_id(1).to(tl.int64)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        seq_len = eos - bos
    else:
        bos = i_n * T_max
        seq_len = T_max

    if seq_len <= 0:
        return

    i_read = (
        (tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1) if IS_SPEC_DECODING else 0
    )
    if i_read < 0:
        return
    init_slot = tl.load(
        ssm_state_indices + i_n * stride_si_seq + i_read * stride_si_tok
    ).to(tl.int64)
    if init_slot <= 0:
        return

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    state_base = (
        ssm_state
        + i_hv * stride_state_hv
        + o_v[:, None] * stride_state_v
        + o_k[None, :]
    )
    b_h = tl.load(
        state_base + init_slot * stride_state_slot, mask=mask_h, other=0.0
    ).to(tl.float32)

    if FUSE_GATES:
        a_exp = tl.exp(tl.load(a_log + i_hv).to(tl.float32))
        dt_b = tl.load(dt_bias + i_hv).to(tl.float32)

    for i_t in range(0, seq_len):
        tok = bos + i_t

        if FUSE_GATES:
            raw_dec = tl.load(decay_or_g + tok * stride_g_tok + i_hv * stride_g_hv).to(
                tl.float32
            )
            x = raw_dec + dt_b
            softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
            log_decay = -a_exp * softplus
            if HAS_DECAY_LOWER_BOUND:
                log_decay = tl.maximum(log_decay, decay_lower_bound)
        else:
            log_decay = tl.load(
                decay_or_g + tok * stride_g_tok + i_hv * stride_g_hv
            ).to(tl.float32)
        b_h *= tl.exp(log_decay)

        k_tok_base = k + tok * stride_k_tok + i_h * stride_k_h + o_k
        v_tok_base = v + tok * stride_v_tok + i_hv * stride_v_hv + o_v
        b_tok_base = beta_or_logits + tok * stride_b_tok + i_hv * stride_b_hv
        for u in tl.static_range(NUM_HOUSEHOLDER):
            b_k = tl.load(k_tok_base + u * stride_k_u, mask=mask_k, other=0.0).to(
                tl.float32
            )
            if USE_QK_L2NORM_IN_KERNEL:
                b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            b_v = tl.load(v_tok_base + u * stride_v_u, mask=mask_v, other=0.0).to(
                tl.float32
            )
            b_beta = tl.load(b_tok_base + u * stride_b_u).to(tl.float32)
            if FUSE_GATES:
                b_beta = tl.sigmoid(b_beta)
            b_delta = (b_v - tl.sum(b_h * b_k[None, :], axis=1)) * b_beta
            b_h += b_delta[:, None] * b_k[None, :]

        b_q = tl.load(
            q + tok * stride_q_tok + i_h * stride_q_h + o_k, mask=mask_k, other=0.0
        ).to(tl.float32)
        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_q *= scale
        b_o = tl.sum(b_h * b_q[None, :], axis=1)
        tl.store(
            o + tok * stride_o_tok + i_hv * stride_o_hv + o_v,
            b_o.to(o.dtype.element_ty),
            mask=mask_v,
        )

        dst_slot = tl.load(
            ssm_state_indices + i_n * stride_si_seq + i_t * stride_si_tok
        ).to(tl.int64)
        if dst_slot > 0:
            tl.store(
                state_base + dst_slot * stride_state_slot,
                b_h.to(ssm_state.dtype.element_ty),
                mask=mask_h,
            )


def fused_recurrent_gdp_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    *,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    decay: torch.Tensor | None = None,
    beta_logits: torch.Tensor | None = None,
    a_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    decay_lower_bound: float | None = None,
    out: torch.Tensor | None = None,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
) -> torch.Tensor:
    """Run Gated DeltaProduct decode in-register across Householder steps."""
    fuse_gates = decay is not None
    if fuse_gates:
        assert (
            g is None
            and beta is None
            and beta_logits is not None
            and a_log is not None
            and dt_bias is not None
        ), "Fused gate mode requires decay, beta_logits, a_log, and dt_bias"
        decay_or_g = decay
        beta_or_logits = beta_logits
    else:
        assert (
            g is not None and beta is not None and decay is None and beta_logits is None
        ), "Pass either (g, beta) or (decay, beta_logits, a_log, dt_bias)"
        decay_or_g = g
        beta_or_logits = beta
        a_log = q
        dt_bias = q

    assert q.ndim == 3 and k.ndim == 4 and v.ndim == 4
    total_tokens, h_qk, k_dim = q.shape
    num_householder = k.shape[2]
    hv = v.shape[1]
    v_dim = v.shape[3]
    assert k.shape == (total_tokens, h_qk, num_householder, k_dim)
    assert v.shape == (total_tokens, hv, num_householder, v_dim)
    assert hv % h_qk == 0
    assert ssm_state.ndim == 4 and ssm_state.shape[1:] == (hv, v_dim, k_dim)
    assert (
        ssm_state.stride(-1) == 1
        and q.stride(-1) == 1
        and k.stride(-1) == 1
        and v.stride(-1) == 1
    )

    if out is None:
        out = torch.empty((total_tokens, hv, v_dim), dtype=q.dtype, device=q.device)
    else:
        assert out.shape == (total_tokens, hv, v_dim) and out.stride(-1) == 1

    if total_tokens == 0:
        return out

    if state_indices.ndim == 1:
        num_seqs = state_indices.shape[0]
        stride_si_seq, stride_si_tok = state_indices.stride(0), 1
    else:
        num_seqs = state_indices.shape[0]
        stride_si_seq, stride_si_tok = state_indices.stride()

    if query_start_loc is None:
        assert total_tokens % num_seqs == 0
        t_max = total_tokens // num_seqs
    else:
        assert query_start_loc.shape[0] == num_seqs + 1
        t_max = total_tokens

    bk = triton.next_power_of_2(k_dim)
    assert bk <= 256, f"Expected k_dim <= 256, got {k_dim}"
    if scale is None:
        scale = 1.0 / math.sqrt(k_dim)

    has_lb = fuse_gates and (decay_lower_bound is not None)
    lb_val = float(decay_lower_bound) if has_lb else 0.0

    sm_count = _device_sm_count(q.device.index or 0) if q.is_cuda else 0
    bv, num_warps, num_stages = _select_gdp_decode_config(v_dim, num_seqs, hv, sm_count)
    grid = (triton.cdiv(v_dim, bv), num_seqs * hv)
    fused_recurrent_gdp_decode_kernel[grid](
        q=q,
        k=k,
        v=v,
        decay_or_g=decay_or_g,
        beta_or_logits=beta_or_logits,
        a_log=a_log,
        dt_bias=dt_bias,
        o=out,
        ssm_state=ssm_state,
        cu_seqlens=query_start_loc,
        ssm_state_indices=state_indices,
        num_accepted_tokens=num_accepted_tokens,
        scale=scale,
        decay_lower_bound=lb_val,
        N=num_seqs,
        T_max=t_max,
        stride_q_tok=q.stride(0),
        stride_q_h=q.stride(1),
        stride_k_tok=k.stride(0),
        stride_k_h=k.stride(1),
        stride_k_u=k.stride(2),
        stride_v_tok=v.stride(0),
        stride_v_hv=v.stride(1),
        stride_v_u=v.stride(2),
        stride_g_tok=decay_or_g.stride(0),
        stride_g_hv=decay_or_g.stride(1),
        stride_b_tok=beta_or_logits.stride(0),
        stride_b_hv=beta_or_logits.stride(1),
        stride_b_u=beta_or_logits.stride(2),
        stride_o_tok=out.stride(0),
        stride_o_hv=out.stride(1),
        stride_state_slot=ssm_state.stride(0),
        stride_state_hv=ssm_state.stride(1),
        stride_state_v=ssm_state.stride(2),
        stride_si_seq=stride_si_seq,
        stride_si_tok=stride_si_tok,
        H=h_qk,
        HV=hv,
        K=k_dim,
        V=v_dim,
        BK=bk,
        BV=bv,
        NUM_HOUSEHOLDER=num_householder,
        FUSE_GATES=fuse_gates,
        HAS_DECAY_LOWER_BOUND=has_lb,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out
