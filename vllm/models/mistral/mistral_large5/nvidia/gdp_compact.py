# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Three Householder steps per token, with only the final query materialized."""

import torch

from vllm import envs
from vllm.platforms.rocm import on_gfx1100
from vllm.third_party.flash_linear_attention.ops.chunk import chunk_gated_delta_rule_fwd
from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices
from vllm.third_party.flash_linear_attention.ops.l2norm import USE_DEFAULT_FLA_NORM
from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.triton_utils import tl, triton


@triton.jit
def _norm_pack(src, dst, T, S: tl.constexpr, B: tl.constexpr):
    rows = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.arange(0, 128)
    token = rows // (6 * S)
    head = rows % 6
    update = (rows // 6) % S
    p = token * 4224 + (head * S + update) * 128
    mask = token < T
    x = tl.load(src + p[:, None] + j[None, :], mask[:, None], 0.0).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, 1)[:, None] + 1.0e-6)
    tl.store(dst + rows[:, None] * 128 + j[None, :], y, mask[:, None])


@triton.jit
def _last_output_kernel(
    q, k, v, h, g, o, cu, idx, scale, BK: tl.constexpr, BM: tl.constexpr
):
    chunk = tl.program_id(0)
    head = tl.program_id(1)
    seq = tl.load(idx + 2 * chunk)
    local = tl.load(idx + 2 * chunk + 1)
    start = tl.load(cu + seq)
    end = tl.load(cu + seq + 1)
    base = start + local * 64
    step = tl.arange(0, 64)
    row = tl.arange(0, BM)
    # A chunk starts 64 * local steps into its sequence. Since 64 % 3 == 1,
    # its first final update is at offset 2 - local % 3.
    last = row * 3 + 2 - local % 3
    qpos = base // 3 + row
    qmask = (base + last < end) & (last < 64)
    tmask = base + step < end
    a = tl.zeros([BM, 64], tl.float32)
    y = tl.zeros([BM, 64], tl.float32)
    for i in range(0, 128, BK):
        d = i + tl.arange(0, BK)
        bq = tl.load(
            q + (qpos[:, None] * 6 + head) * 128 + d[None, :], qmask[:, None], 0.0
        )
        bk = tl.load(
            k + ((base + step[None, :]) * 6 + head) * 128 + d[:, None],
            tmask[None, :],
            0.0,
        )
        bh = tl.load(h + ((chunk * 6 + head) * 64 + step[:, None]) * 128 + d[None, :])
        y += tl.dot(bq, tl.trans(bh))
        a += tl.dot(bq, bk)
    gq = tl.load(g + (base + last) * 6 + head, qmask, 0.0)
    gk = tl.load(g + (base + step) * 6 + head, tmask, 0.0)
    y = y * exp(gq)[:, None]
    a = a * exp(gq[:, None] - gk[None, :])
    a = tl.where(
        (last[:, None] >= step[None, :]) & qmask[:, None] & tmask[None, :], a, 0.0
    )
    bv = tl.load(
        v + ((base + step[:, None]) * 6 + head) * 64 + step[None, :],
        tmask[:, None],
        0.0,
    )
    y = y * scale + tl.dot(a.to(bv.dtype), bv) * scale
    tl.store(o + (qpos[:, None] * 6 + head) * 64 + step[None, :], y, qmask[:, None])


def can_compact(q, k, v, g, beta, initial_state, cu):
    t = q.size(0)
    return (
        q.is_cuda
        and on_gfx1100()
        and 512 <= t <= 262144
        and not envs.VLLM_BATCH_INVARIANT
        and not USE_DEFAULT_FLA_NORM
        and FLA_CHUNK_SIZE == 64
        and not torch.is_grad_enabled()
        and initial_state is not None
        and cu.ndim == 1
        and initial_state.shape == (cu.size(0) - 1, 6, 64, 128)
        and g.shape == (t, 6)
        and beta.shape == (t, 6, 3)
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and g.dtype == beta.dtype == torch.float32
        and cu.dtype in (torch.int32, torch.int64)
        and all(x.device == q.device for x in (k, v, g, beta, initial_state, cu))
        and q.shape[1:] == (6, 128)
        and k.shape == (t, 6, 3, 128)
        and v.shape == (t, 6, 3, 64)
        and q.stride() == (4224, 128, 1)
        and k.stride() == (4224, 384, 128, 1)
        and q.storage_offset() % 8 == 0
        and k.storage_offset() % 8 == 0
    )


def _compact_output(q, k, v, h, g, scale, cu_seqlens, chunk_indices, core_attn_out):
    if chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, 64)
    out = v.new_empty((1, q.size(1), 6, 64))
    _last_output_kernel[(len(chunk_indices), 6)](
        q,
        k,
        v,
        h,
        g,
        out,
        cu_seqlens,
        chunk_indices,
        scale,
        32,
        32,
        num_warps=4,
        num_stages=3,
    )
    return out


def compact_prefill(q, k, v, g, beta, initial_state, cu):
    t = q.size(0)
    with torch.accelerator.device_index(q.device.index):
        x = q.new_empty((1, t, 6, 128))
        y = k.new_empty((1, t * 3, 6, 128))
        _norm_pack[(triton.cdiv(6 * t, 32),)](q, x, t, 1, 32, num_warps=4)
        _norm_pack[(triton.cdiv(18 * t, 32),)](k, y, t, 3, 32, num_warps=4)
        decay = g.new_zeros((t, 3, 6))
        decay[:, 0] = g
        _, out, _, final, *_ = chunk_gated_delta_rule_fwd(
            q=x,
            k=y,
            v=v.transpose(1, 2).contiguous().view(1, t * 3, 6, 64),
            g=decay.view(1, t * 3, 6),
            beta=beta.transpose(1, 2).contiguous().view(1, t * 3, 6),
            scale=128**-0.5,
            initial_state=initial_state.contiguous(),
            output_final_state=True,
            cu_seqlens=cu.contiguous(),
            output_fn=_compact_output,
        )
        return out[0], final
