# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused FP8 MQA prefill logits for four 128-wide index heads on AMD RDNA."""

from functools import lru_cache

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


@triton.jit(do_not_specialize=["m", "n"])
def _rdna_fp8_mqa_logits_kernel(
    q_ptr,
    k_ptr,
    scale_ptr,
    weight_ptr,
    low_ptr,
    high_ptr,
    out_ptr,
    m,
    n,
    sm: tl.constexpr,
    sh: tl.constexpr,
    sd: tl.constexpr,
    skn: tl.constexpr,
    skd: tl.constexpr,
    swm: tl.constexpr,
    swh: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    INPUT_MODE: tl.constexpr,
):
    qh = tl.program_id(0) * BM + tl.arange(0, BM)
    qi = qh // H
    head = qh % H
    ki = tl.program_id(1) * BN + tl.arange(0, BN)
    rd = tl.arange(0, BK)
    dot = tl.full((BM, BN), 0, tl.float32)
    for block in tl.static_range(D // BK):
        d = block * BK + rd
        q = tl.load(
            q_ptr + qi[:, None] * sm + head[:, None] * sh + d[None, :] * sd,
            mask=qi[:, None] < m,
            other=0.0,
        )
        k = tl.load(
            k_ptr + ki[None, :] * skn + d[:, None] * skd,
            mask=ki[None, :] < n,
            other=0.0,
        )
        if INPUT_MODE == 2:
            q = q.to(tl.bfloat16)
            k = k.to(tl.bfloat16)
        dot = tl.dot(q, k, dot)

    # Preserve the BF16 matrix product rounding of fp8_mqa_logits_torch.
    scales = tl.load(scale_ptr + ki, mask=ki < n, other=0)
    weights = tl.load(weight_ptr + qi * swm + head * swh, mask=qi < m, other=0)
    score = dot.to(tl.bfloat16).to(tl.float32) * scales[None, :]
    weighted = tl.maximum(score, 0.0) * weights[:, None]
    logits = tl.sum(tl.reshape(weighted, (BM // H, H, BN)), 1)

    rows = tl.program_id(0) * (BM // H) + tl.arange(0, BM // H)
    lo = tl.load(low_ptr + rows, mask=rows < m, other=0)
    hi = tl.load(high_ptr + rows, mask=rows < m, other=0)
    logits = tl.where(
        (ki[None, :] >= lo[:, None]) & (ki[None, :] < hi[:, None]),
        logits,
        -float("inf"),
    )
    tl.store(
        out_ptr + rows[:, None] * n + ki[None, :],
        logits,
        mask=(rows[:, None] < m) & (ki[None, :] < n),
    )


@lru_cache(maxsize=8)
def _architecture(device: torch.device) -> str:
    properties = torch.cuda.get_device_properties(device)
    return getattr(properties, "gcnArchName", "").split(":")[0]


def try_rdna_fp8_mqa_logits(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    *,
    split_k: list[torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """Return fused logits on supported RDNA inputs, or None for fallback."""
    k, scale = kv
    if (
        not q.is_cuda
        or q.ndim != 3
        or q.shape[1:] != (4, 128)
        or k.ndim != 2
        or k.shape[1] != 128
        or q.shape[0] == 0
        or k.shape[0] == 0
        or q.dtype != torch.float8_e4m3fn
        or k.dtype != q.dtype
        or weights.shape != q.shape[:2]
        or scale.numel() != k.shape[0]
        or lo.numel() != q.shape[0]
        or hi.numel() != q.shape[0]
    ):
        return None

    arch = _architecture(q.device)
    if arch not in {"gfx1100", "gfx1151", "gfx1201"}:
        return None

    m, h, d = q.shape
    n = k.shape[0]
    # Use FP8 dots on RDNA4. RDNA3 and RDNA3.5 benefit from BF16 pre-conversion,
    # or tile-local conversion for small query tiles with long KV histories.
    if arch == "gfx1201":
        input_mode = 1
    elif m <= 32 and n >= 100000:
        input_mode = 2
    else:
        input_mode = 0
        q = q.to(torch.bfloat16)
        # Query slices of one gather share the same unscaled keys.
        if split_k and split_k[0].shape == k.shape:
            k = split_k[0]
        else:
            k = k.to(torch.bfloat16)
            if split_k is not None:
                split_k[:] = [k]

    scale = scale.reshape(-1).contiguous()
    lo = lo.reshape(-1).contiguous()
    hi = hi.reshape(-1).contiguous()
    out = torch.empty((m, n), dtype=torch.float32, device=q.device)
    if arch != "gfx1201" and m <= 32 and n >= 65536:
        bm, bn, bk = 32, 64, 64
    else:
        bm, bn, bk = 64, 128, 32

    logger.info_once("Using fused RDNA FP8 MQA prefill logits on %s", arch)
    _rdna_fp8_mqa_logits_kernel[(triton.cdiv(m * h, bm), triton.cdiv(n, bn))](
        q,
        k,
        scale,
        weights,
        lo,
        hi,
        out,
        m,
        n,
        *q.stride(),
        *k.stride(),
        *weights.stride(),
        h,
        d,
        bm,
        bn,
        bk,
        input_mode,
        num_warps=4,
    )
    return out
