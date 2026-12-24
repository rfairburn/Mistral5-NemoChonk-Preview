# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused on-the-fly MXFP4 (W4A16) Triton MoE GEMV and GEMM kernels.

Unpacks E2M1 nibbles and E8M0 block scales (block size 32) directly in
registers inside the MoE GEMV/GEMM kernels, avoiding materializing BF16
expert weights in HBM. Works on any Triton-supported GPU (ROCm RDNA/CDNA
and CUDA) and is CUDA/HIP-graph safe (no host synchronization).
"""

import torch

from vllm import envs
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _e2m1_to_f32(code):
    exp = (code >> 1) & 0x3
    mantissa = code & 0x1
    nonzero = (exp > 0) | (mantissa > 0)
    f32_exp = tl.where(nonzero, exp + 126, 0)
    f32_mantissa = tl.where(exp > 0, mantissa, 0)
    bits = ((code >> 3) << 31) | (f32_exp << 23) | (f32_mantissa << 22)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _e8m0_to_f32(scale_u8):
    s = scale_u8.to(tl.int32)
    return tl.where(s == 0, 0x00400000, s << 23).to(tl.float32, bitcast=True)


@triton.jit
def _gemv_e2m1_to_f32(code):
    mag = code & 7
    val = tl.where(mag > 1, (mag << 22) + (126 << 23), mag * (126 << 23))
    bits = ((code >> 3) << 31) | val
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _unpack_half(raw, scale):
    # Put both E2M1 nibbles in FP16 lanes, biased by -14.
    # Magnitude 1 uses an FP16 subnormal before rescaling.
    spread = (raw | (raw << 12)).to(tl.uint32)
    bits = ((spread << 9) & 0x0E000E00) | ((spread << 12) & 0x80008000)
    lo = bits.to(tl.uint16).to(tl.float16, bitcast=True)
    hi = (bits >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    return (lo * scale).to(tl.float32), (hi * scale).to(tl.float32)


@triton.jit
def _unpack_pair(raw, HALF: tl.constexpr):
    if HALF:
        return _unpack_half(raw, 16384.0)
    return _gemv_e2m1_to_f32(raw & 15), _gemv_e2m1_to_f32(raw >> 4)


@triton.jit
def _match_expert_slots(ids, partners, slots, BLOCK: tl.constexpr):
    slot = tl.program_id(0)
    expert = tl.load(ids + slot)
    i = tl.arange(0, BLOCK)
    same = (tl.load(ids + i, i < slots, -1) == expert) & (expert >= 0)
    # Even occurrences compute the next matching slot too. Odd ones skip.
    odd = tl.sum((same & (i < slot)).to(tl.int32), 0) & 1
    other = tl.min(tl.where(same & (i > slot), i, slots), 0)
    tl.store(partners + slot, tl.where(odd, -1, other))


@triton.jit
def _w1_tile(
    a, b, scales, c, slot, other, expert, col, PAIR: tl.constexpr, HALF: tl.constexpr
):
    wp = b + expert * 393216 + col[:, None] * 384
    sp = scales + expert * 24576 + col[:, None] * 24
    acc = tl.zeros((8,), tl.float32)
    if PAIR:
        acc2 = tl.zeros((8,), tl.float32)
    for k in range(0, 768, 128):
        x = tl.load(a + (slot // 10) * 768 + k + tl.arange(0, 128)).to(tl.float32)
        xl, xh = tl.split(tl.reshape(x, (64, 2)))
        if PAIR:
            z = tl.load(a + (other // 10) * 768 + k + tl.arange(0, 128)).to(tl.float32)
            zl, zh = tl.split(tl.reshape(z, (64, 2)))
        raw = tl.load(wp + k // 2 + tl.arange(0, 64)[None, :]).to(tl.int32)
        sc = _e8m0_to_f32(tl.load(sp + k // 32 + tl.arange(0, 4)[None, :]))
        f = tl.reshape(tl.broadcast_to(sc[:, :, None], (8, 4, 16)), (8, 64))
        lo, hi = _unpack_pair(raw, HALF)
        lo *= f
        hi *= f
        acc += tl.sum(lo * xl[None, :] + hi * xh[None, :], 1)
        if PAIR:
            acc2 += tl.sum(lo * zl[None, :] + hi * zh[None, :], 1)
    tl.store(c + slot * 1024 + col, acc.to(tl.bfloat16))
    if PAIR:
        tl.store(c + other * 1024 + col, acc2.to(tl.bfloat16))


@triton.jit
def _paired_w1(a, b, scales, c, ids, partners, slots, HALF: tl.constexpr):
    slot = tl.program_id(1)
    other = tl.load(partners + slot)
    if other < 0:
        return
    expert = tl.load(ids + slot).to(tl.int32)
    col = tl.program_id(0) * 8 + tl.arange(0, 8)
    if expert < 0:
        tl.store(c + slot * 1024 + col, tl.zeros((8,), tl.bfloat16))
    elif other < slots:
        _w1_tile(a, b, scales, c, slot, other, expert, col, True, HALF)
    else:
        _w1_tile(a, b, scales, c, slot, other, expert, col, False, HALF)


@triton.jit
def _fused_mxfp4_moe_gemv_kernel(
    a_ptr,
    b_ptr,
    bs_ptr,
    c_ptr,
    topk_ids_ptr,
    topk_w_ptr,
    expert_map_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bse: tl.constexpr,
    stride_bsn: tl.constexpr,
    stride_bsk: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    top_k: tl.constexpr,
    A_IS_EXPANDED: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HALF: tl.constexpr,
):
    slot = tl.program_id(0)
    pid_n = tl.program_id(1)

    expert_id = tl.load(topk_ids_ptr + slot).to(tl.int64)
    if HAS_EXPERT_MAP and expert_id >= 0:
        expert_id = tl.load(expert_map_ptr + expert_id).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    if expert_id < 0:
        tl.store(
            c_ptr + slot.to(tl.int64) * stride_cm + offs_n * stride_cn,
            tl.zeros((BLOCK_N,), dtype=c_ptr.dtype.element_ty),
            mask=mask_n,
        )
        return

    a_row = slot if A_IS_EXPANDED else (slot // top_k)
    a_base = a_ptr + a_row.to(tl.int64) * stride_am
    b_base = b_ptr + expert_id * stride_be + offs_n[:, None].to(tl.int64) * stride_bn
    bs_base = (
        bs_ptr + expert_id * stride_bse + offs_n[:, None].to(tl.int64) * stride_bsn
    )

    HALF_K: tl.constexpr = BLOCK_K // 2
    NUM_SCALES: tl.constexpr = BLOCK_K // 32
    offs_k_full = tl.arange(0, BLOCK_K)
    offs_k_half = tl.arange(0, HALF_K)
    offs_k_scale = tl.arange(0, NUM_SCALES)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k in range(0, K, BLOCK_K):
        k_full = k + offs_k_full
        a_vec = tl.load(a_base + k_full * stride_ak, mask=k_full < K, other=0.0).to(
            tl.float32
        )
        a_lo, a_hi = tl.split(tl.reshape(a_vec, (HALF_K, 2)))

        k_half = (k // 2) + offs_k_half
        packed = tl.load(
            b_base + k_half[None, :] * stride_bk,
            mask=mask_n[:, None] & (k_half[None, :] < (K // 2)),
            other=0,
        ).to(tl.int32)

        k_sc = (k // 32) + offs_k_scale
        sc = _e8m0_to_f32(
            tl.load(
                bs_base + k_sc[None, :] * stride_bsk,
                mask=mask_n[:, None] & (k_sc[None, :] < (K // 32)),
                other=127,
            )
        )
        sc_rep = tl.reshape(
            tl.broadcast_to(sc[:, :, None], (BLOCK_N, NUM_SCALES, 16)),
            (BLOCK_N, HALF_K),
        )

        w_lo, w_hi = _unpack_pair(packed, HALF)
        w_lo *= sc_rep
        w_hi *= sc_rep

        acc += tl.sum(w_lo * a_lo[None, :] + w_hi * a_hi[None, :], axis=1)

    if MUL_ROUTED_WEIGHT:
        rw = tl.load(topk_w_ptr + slot).to(tl.float32)
        acc = acc * rw

    tl.store(
        c_ptr + slot.to(tl.int64) * stride_cm + offs_n * stride_cn,
        acc.to(c_ptr.dtype.element_ty),
        mask=mask_n,
    )


@triton.jit
def _fused_mxfp4_moe_gemm_kernel(
    a_ptr,
    b_ptr,
    bs_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_bse,
    stride_bsn,
    stride_bsk,
    stride_cm,
    stride_cn,
    top_k_div: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    if off_experts == -1:
        c_ptrs = c_ptr + offs_token[:, None] * stride_cm + offs_cn[None, :] * stride_cn
        tl.store(
            c_ptrs,
            tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=c_ptr.dtype.element_ty),
            mask=token_mask[:, None] & (offs_cn[None, :] < N),
        )
        return

    HALF_K: tl.constexpr = BLOCK_SIZE_K // 2
    NUM_SCALES: tl.constexpr = BLOCK_SIZE_K // 32
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_kh = tl.arange(0, HALF_K)
    offs_ks = tl.arange(0, NUM_SCALES)

    a_ptrs = (
        a_ptr
        + (offs_token[:, None] // top_k_div) * stride_am
        + offs_k[None, :] * stride_ak
    )
    b_base = b_ptr + off_experts * stride_be + offs_n[:, None].to(tl.int64) * stride_bn
    bs_base = (
        bs_ptr + off_experts * stride_bse + offs_n[:, None].to(tl.int64) * stride_bsn
    )

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_off = k * BLOCK_SIZE_K
        a = tl.load(
            a_ptrs + k_off * stride_ak,
            mask=token_mask[:, None] & ((k_off + offs_k[None, :]) < K),
            other=0.0,
        )
        kh = (k_off // 2) + offs_kh
        packed = tl.load(
            b_base + kh[None, :] * stride_bk,
            mask=kh[None, :] < (K // 2),
            other=0,
        ).to(tl.int32)
        ks = (k_off // 32) + offs_ks
        sc = _e8m0_to_f32(
            tl.load(
                bs_base + ks[None, :] * stride_bsk,
                mask=ks[None, :] < (K // 32),
                other=127,
            )
        )
        sc_rep = tl.reshape(
            tl.broadcast_to(sc[:, :, None], (BLOCK_SIZE_N, NUM_SCALES, 16)),
            (BLOCK_SIZE_N, HALF_K),
        )
        w_lo = (_e2m1_to_f32(packed & 0xF) * sc_rep).to(a.dtype)
        w_hi = (_e2m1_to_f32(packed >> 4) * sc_rep).to(a.dtype)
        b_nk = tl.reshape(tl.join(w_lo, w_hi), (BLOCK_SIZE_N, BLOCK_SIZE_K))
        b_kn = tl.trans(b_nk)
        accumulator = tl.dot(a, b_kn, accumulator)

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
        accumulator = accumulator * moe_weight[:, None]

    c_ptrs = c_ptr + offs_token[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    tl.store(
        c_ptrs,
        accumulator.to(c_ptr.dtype.element_ty),
        mask=token_mask[:, None] & (offs_cn[None, :] < N),
    )


@triton.jit
def _scaled_bits(code, exp):
    mag = code & 7
    bias = (exp - 1) << 7
    normal = tl.where(mag > 1, bias + (mag << 6), mag * bias)
    return (normal | ((code & 8) << 12)).to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _scaled_pair_bits(packed, exp):
    # Separate E2M1 nibbles into 16-bit lanes. For magnitude m, bit 13 of
    # 1024*(m+7) + 72*m+48 flags nonzero; bits 6:9 give 0, 1, 3, ..., 8.
    pair = ((packed & 15) | (packed << 12)).to(tl.uint32)
    t = (pair & 0x70007) * 1096 + 0x1C301C30
    # With exp in [2, 252], both magnitudes fit below the sign bit.
    bias = (((exp << 7) - 192) & 0x7FFF).to(tl.uint32)
    bits = ((t >> 13) & 0x10001) * bias + (t & 0x03C003C0)
    bits = bits | ((pair & 0x80008) << 12)
    lo = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)
    hi = (bits >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    return lo, hi


@triton.jit
def _clamp16_relu2(acc):
    x = acc.to(tl.bfloat16).to(tl.float32)
    clamped = (16.0 * tldevice.tanh(x * 0.0625)).to(tl.bfloat16)
    relu = tl.maximum(0.0, clamped.to(tl.float32))
    return (relu * relu).to(tl.bfloat16)


@triton.jit
def _mxfp4_gemm_subtile(
    a_ptr,
    b_ptr,
    bs_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    row_start,
    expert_id,
    pid_n,
    N: tl.constexpr,
    K: tl.constexpr,
    num_valid_tokens,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bse: tl.constexpr,
    stride_bsn: tl.constexpr,
    stride_bsk: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    top_k_div: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    relu2_ptr,
    ROWS_0: tl.constexpr,
    ROWS_1: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """The GEMM of `_fused_mxfp4_moe_gemm_kernel` for the first
    ROWS_0 + ROWS_1 rows of one aligned block.

    ROWS_1 > 0 adds a second dot (dot tiles must be powers of two) that shares
    the unpacked weights with the first. No `return`: it is called from a branch.
    """
    offs_n = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    HALF_K: tl.constexpr = BLOCK_SIZE_K // 2
    NUM_SCALES: tl.constexpr = BLOCK_SIZE_K // 32
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_kh = tl.arange(0, HALF_K)
    offs_ks = tl.arange(0, NUM_SCALES)

    b_base = b_ptr + expert_id * stride_be + offs_n[:, None].to(tl.int64) * stride_bn
    bs_base = (
        bs_ptr + expert_id * stride_bse + offs_n[:, None].to(tl.int64) * stride_bsn
    )

    scale_idx = tl.arange(0, 32)
    all_scales = tl.load(
        bs_base + scale_idx[None, :] * stride_bsk,
        mask=scale_idx[None, :] < K // 32,
        other=127,
    ).to(tl.int32)
    normal = tl.max(tl.abs(all_scales - 127)) <= 125

    rows_0 = row_start + tl.arange(0, ROWS_0).to(tl.int64)
    token_0 = tl.load(sorted_token_ids_ptr + rows_0).to(tl.int64)
    mask_0 = token_0 < num_valid_tokens
    a_ptrs_0 = (
        a_ptr
        + (token_0[:, None] // top_k_div) * stride_am
        + offs_k[None, :] * stride_ak
    )
    acc_0 = tl.zeros((ROWS_0, BLOCK_SIZE_N), dtype=tl.float32)
    if ROWS_1 > 0:
        rows_1 = row_start + ROWS_0 + tl.arange(0, ROWS_1).to(tl.int64)
        token_1 = tl.load(sorted_token_ids_ptr + rows_1).to(tl.int64)
        mask_1 = token_1 < num_valid_tokens
        a_ptrs_1 = (
            a_ptr
            + (token_1[:, None] // top_k_div) * stride_am
            + offs_k[None, :] * stride_ak
        )
        acc_1 = tl.zeros((ROWS_1, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_off = k * BLOCK_SIZE_K
        a_0 = tl.load(
            a_ptrs_0 + k_off * stride_ak,
            mask=mask_0[:, None] & ((k_off + offs_k[None, :]) < K),
            other=0.0,
        )
        kh = (k_off // 2) + offs_kh
        packed = tl.load(
            b_base + kh[None, :] * stride_bk,
            mask=kh[None, :] < (K // 2),
            other=0,
        ).to(tl.int32)
        ks = (k_off // 32) + offs_ks
        scales = tl.load(bs_base + ks[None, :] * stride_bsk).to(tl.int32)
        exp = tl.reshape(
            tl.broadcast_to(scales[:, :, None], (BLOCK_SIZE_N, NUM_SCALES, 16)),
            (BLOCK_SIZE_N, HALF_K),
        )
        if normal:
            if BLOCK_SIZE_K == 32:
                w_lo, w_hi = _scaled_pair_bits(packed, exp)
            else:
                w_lo = _scaled_bits(packed & 15, exp)
                w_hi = _scaled_bits(packed >> 4, exp)
        else:
            scale = _e8m0_to_f32(exp)
            w_lo = (_gemv_e2m1_to_f32(packed & 15) * scale).to(tl.bfloat16)
            w_hi = (_gemv_e2m1_to_f32(packed >> 4) * scale).to(tl.bfloat16)
        b_nk = tl.reshape(tl.join(w_lo, w_hi), (BLOCK_SIZE_N, BLOCK_SIZE_K))
        b_kn = tl.trans(b_nk)
        acc_0 = tl.dot(a_0, b_kn, acc_0)
        if ROWS_1 > 0:
            a_1 = tl.load(
                a_ptrs_1 + k_off * stride_ak,
                mask=mask_1[:, None] & ((k_off + offs_k[None, :]) < K),
                other=0.0,
            )
            acc_1 = tl.dot(a_1, b_kn, acc_1)

    if MUL_ROUTED_WEIGHT:
        weight_0 = tl.load(topk_weights_ptr + token_0, mask=mask_0, other=0.0)
        acc_0 = acc_0 * weight_0[:, None]
    offsets_0 = token_0[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    store_0 = mask_0[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptr + offsets_0, acc_0.to(c_ptr.dtype.element_ty), mask=store_0)
    if relu2_ptr is not None:
        tl.store(relu2_ptr + offsets_0, _clamp16_relu2(acc_0), mask=store_0)
    if ROWS_1 > 0:
        if MUL_ROUTED_WEIGHT:
            weight_1 = tl.load(topk_weights_ptr + token_1, mask=mask_1, other=0.0)
            acc_1 = acc_1 * weight_1[:, None]
        offsets_1 = token_1[:, None] * stride_cm + offs_cn[None, :] * stride_cn
        store_1 = mask_1[:, None] & (offs_cn[None, :] < N)
        tl.store(c_ptr + offsets_1, acc_1.to(c_ptr.dtype.element_ty), mask=store_1)
        if relu2_ptr is not None:
            tl.store(relu2_ptr + offsets_1, _clamp16_relu2(acc_1), mask=store_1)


@triton.jit
def _fused_mxfp4_moe_gemm_adaptive_kernel(
    a_ptr,
    b_ptr,
    bs_ptr,
    c_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    EM,
    num_valid_tokens,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bse: tl.constexpr,
    stride_bsn: tl.constexpr,
    stride_bsk: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    top_k_div: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    relu2_ptr=None,
):
    # Aligned expert blocks contain all valid slots before the padding.
    tl.static_assert(BLOCK_SIZE_M == 64)
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, 64)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * 64 >= num_tokens_post_padded:
        return

    row_start = pid_m * 64
    expert_id = tl.load(expert_ids_ptr + pid_m).to(tl.int64)

    if expert_id == -1:
        offs_token = tl.load(
            sorted_token_ids_ptr + row_start + tl.arange(0, 64).to(tl.int64)
        ).to(tl.int64)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        tl.store(
            c_ptr + offs_token[:, None] * stride_cm + offs_cn[None, :] * stride_cn,
            tl.zeros((64, BLOCK_SIZE_N), dtype=c_ptr.dtype.element_ty),
            mask=(offs_token[:, None] < num_valid_tokens) & (offs_cn[None, :] < N),
        )
        return

    args = (
        a_ptr,
        b_ptr,
        bs_ptr,
        c_ptr,
        topk_weights_ptr,
        sorted_token_ids_ptr,
        row_start,
        expert_id,
        pid_n,
        N,
        K,
        num_valid_tokens,
        stride_am,
        stride_ak,
        stride_be,
        stride_bn,
        stride_bk,
        stride_bse,
        stride_bsn,
        stride_bsk,
        stride_cm,
        stride_cn,
        top_k_div,
        MUL_ROUTED_WEIGHT,
    )
    if tl.load(sorted_token_ids_ptr + row_start + 32) >= num_valid_tokens:
        if tl.load(sorted_token_ids_ptr + row_start + 16) >= num_valid_tokens:
            _mxfp4_gemm_subtile(*args, relu2_ptr, 16, 0, BLOCK_SIZE_N, BLOCK_SIZE_K)
        else:
            _mxfp4_gemm_subtile(*args, relu2_ptr, 32, 0, BLOCK_SIZE_N, BLOCK_SIZE_K)
    elif tl.load(sorted_token_ids_ptr + row_start + 48) >= num_valid_tokens:
        _mxfp4_gemm_subtile(*args, relu2_ptr, 32, 16, BLOCK_SIZE_N, BLOCK_SIZE_K)
    else:
        _mxfp4_gemm_subtile(*args, relu2_ptr, 64, 0, BLOCK_SIZE_N, BLOCK_SIZE_K)


# (N, K) per rank of the two projections the adaptive tail was prepared for:
# TP4 up (4096/4 x 768) and down (768 x 4096/4). Others use the plain kernel.
_ADAPTIVE_TAIL_SHAPES = frozenset({(1024, 768), (768, 1024)})


def _can_use_adaptive_tail(
    a: torch.Tensor, c: torch.Tensor, N: int, K: int, tile: tuple[int, int, int]
) -> bool:
    return (
        tile == (64, 64, 64)
        and (N, K) in _ADAPTIVE_TAIL_SHAPES
        and a.dtype == torch.bfloat16
        and c.dtype == torch.bfloat16
    )


@triton.jit
def _compact_pairs(a_ptr, index_ptr, count_ptr):
    slot = tl.program_id(0)
    pair = tl.arange(0, 512)
    bits = tl.load(a_ptr + slot * 512 + pair)
    active = (bits & 0x7FFF7FFF) != 0
    pos = tl.cumsum(active.to(tl.int32), 0)
    tl.store(index_ptr + slot * 512 + pos - 1, pair, active)
    tl.store(count_ptr + slot, tl.sum(active.to(tl.int32), 0))


@triton.jit
def _clamped_relu2_bits(x, scale, inv_scale):
    clamped = (scale * tldevice.tanh(x * inv_scale)).to(tl.bfloat16)
    relu = tl.maximum(0.0, clamped.to(tl.float32))
    return (relu * relu).to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32)


@triton.jit
def _relu2_compact_pairs(x_ptr, out_ptr, index_ptr, count_ptr, scale, inv_scale):
    slot = tl.program_id(0)
    pair = tl.arange(0, 512)
    raw = tl.load(x_ptr + slot * 512 + pair)
    lo = (raw << 16).to(tl.float32, bitcast=True)
    hi = (raw & -65536).to(tl.float32, bitcast=True)
    lo = _clamped_relu2_bits(lo, scale, inv_scale)
    hi = _clamped_relu2_bits(hi, scale, inv_scale)
    bits = (lo & 0xFFFF) | (hi << 16)
    tl.store(out_ptr + slot * 512 + pair, bits)
    active = (bits & 0x7FFF7FFF) != 0
    pos = tl.cumsum(active.to(tl.int32), 0)
    tl.store(index_ptr + slot * 512 + pos - 1, pair, active)
    tl.store(count_ptr + slot, tl.sum(active.to(tl.int32), 0))


@triton.jit
def _sparse_dot(
    a_ptr,
    weights,
    scales,
    index_ptr,
    slot,
    dense,
    count,
    HALF: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    FOLD: tl.constexpr,
):
    acc = tl.zeros((BLOCK_N,), tl.float32)
    for t in range(0, count, BLOCK_K):
        p = t + tl.arange(0, BLOCK_K)
        idx = tl.load(index_ptr + slot * 512 + p, (p < count) & ~dense, 0)
        idx = tl.where(dense, p, idx)
        raw = tl.load(a_ptr + slot * 512 + idx, p < count, 0)
        lo = (raw << 16).to(tl.float32, bitcast=True)
        hi = (raw & -65536).to(tl.float32, bitcast=True)
        code = tl.load(weights + idx[:, None] * 768).to(tl.int32)
        exp = tl.load(scales + (idx[:, None] // 16) * 768)
        if FOLD:
            # Fuse the unpack bias and E8M0 scale into one exact half product.
            bits = ((exp.to(tl.int32) - 98) << 10).to(tl.uint16)
            w_lo, w_hi = _unpack_half(code, bits.to(tl.float16, bitcast=True))
        else:
            scale = _e8m0_to_f32(exp)
            w_lo, w_hi = _unpack_pair(code, HALF)
            w_lo *= scale
            w_hi *= scale
        acc += tl.sum(w_lo * lo[:, None] + w_hi * hi[:, None], axis=0)
    return acc


@triton.jit
def _sparse_w2(
    a_ptr,
    b_ptr,
    scale_ptr,
    ids_ptr,
    router_ptr,
    index_ptr,
    count_ptr,
    out_ptr,
    HALF: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    slot = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    expert = tl.load(ids_ptr + slot).to(tl.int32)
    acc = tl.zeros((BLOCK_N,), tl.float32)
    if expert >= 0:
        weights = b_ptr + expert * 393216 + cols[None, :]
        scales = scale_ptr + expert * 24576 + cols[None, :]
        # Do not skip zero times a non-finite dequantized weight.
        exps = tl.load(scales + tl.arange(0, 32)[:, None] * 768)
        largest = tl.max(exps.to(tl.int32))
        dense = largest > 252
        count = tl.where(dense, 512, tl.load(count_ptr + slot))
        # Both the multiplier and every nonzero E2M1 product must fit FP16.
        if HALF and (tl.min(exps.to(tl.int32)) >= 104) & (largest <= 128):
            acc = _sparse_dot(
                a_ptr,
                weights,
                scales,
                index_ptr,
                slot,
                dense,
                count,
                HALF,
                BLOCK_N,
                BLOCK_K,
                True,
            )
        else:
            acc = _sparse_dot(
                a_ptr,
                weights,
                scales,
                index_ptr,
                slot,
                dense,
                count,
                HALF,
                BLOCK_N,
                BLOCK_K,
                False,
            )
        acc *= tl.load(router_ptr + slot).to(tl.float32)
    tl.store(out_ptr + slot * 768 + cols, acc.to(tl.bfloat16))


def invoke_fused_mxfp4_moe_gemv(
    a: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    c: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    a_is_expanded: bool,
    mul_routed_weight: bool,
    expert_map: torch.Tensor | None = None,
    relu2_in: torch.Tensor | None = None,
    relu2_scale: float = 0.0,
) -> bool:
    """Returns whether `relu2_in` was activated into `a` on the way."""
    num_tokens, top_k = topk_ids.shape
    num_slots = num_tokens * top_k
    if num_slots == 0:
        return False
    N = b.shape[1]
    K = b.shape[2] * 2
    if b_scale.ndim == 2:
        b_scale = b_scale.view(b.shape[0], N, K // 32)
    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1)
    c_2d = c.view(num_slots, N)
    a_2d = a.view(-1, K)

    gfx1100 = False
    if torch.version.hip and num_tokens <= 16 and top_k == 10:
        from vllm.platforms.rocm import on_gfx1100

        gfx1100 = on_gfx1100()
    half = (
        gfx1100
        and not envs.VLLM_BATCH_INVARIANT
        and flat_ids.dtype in (torch.int32, torch.int64)
    )

    if (
        a_is_expanded
        and mul_routed_weight
        and expert_map is None
        and top_k == 10
        and num_tokens <= 16
        and b.dtype == b_scale.dtype == torch.uint8
        and a_2d.dtype == c_2d.dtype == torch.bfloat16
        and a_2d.is_contiguous()
        and a_2d.storage_offset() % 2 == 0
        and b.shape == (512, 768, 512)
        and b.stride() == (393216, 1, 768)
        and b_scale.shape == (512, 768, 32)
        and b_scale.stride() == (24576, 1, 768)
        and c_2d.is_contiguous()
        and flat_ids.is_contiguous()
        and flat_w.is_contiguous()
    ):
        pairs = a_2d.view(torch.int32)
        index = torch.empty_like(pairs)
        counts = pairs.new_empty((num_slots,))
        if relu2_in is None:
            _compact_pairs[(num_slots,)](pairs, index, counts, num_warps=2)
        else:
            _relu2_compact_pairs[(num_slots,)](
                relu2_in.view(-1, K).view(torch.int32),
                pairs,
                index,
                counts,
                relu2_scale,
                1.0 / relu2_scale,
                num_warps=2,
            )
        bk = 32 if num_tokens <= 3 else 16
        _sparse_w2[(num_slots, 12)](
            pairs,
            b,
            b_scale,
            flat_ids,
            flat_w,
            index,
            counts,
            c_2d,
            half,
            64,
            bk,
            num_warps=bk // 8,
        )
        return relu2_in is not None

    if relu2_in is not None:
        return False

    w1 = (
        gfx1100
        and not a_is_expanded
        and not mul_routed_weight
        and expert_map is None
        and top_k == 10
        and b.shape == (512, 1024, 384)
        and b_scale.shape == (512, 1024, 24)
        and b.dtype == b_scale.dtype == torch.uint8
        and a_2d.dtype == c_2d.dtype == torch.bfloat16
        and all(t.is_contiguous() for t in (a_2d, b, b_scale, c_2d, flat_ids))
    )
    if w1 and num_tokens >= 6:
        partners = flat_ids.new_empty((num_slots,), dtype=torch.int32)
        _match_expert_slots[(num_slots,)](
            flat_ids,
            partners,
            num_slots,
            triton.next_power_of_2(num_slots),
            num_warps=1,
        )
        _paired_w1[(128, num_slots)](
            a_2d, b, b_scale, c_2d, flat_ids, partners, num_slots, half, num_warps=1
        )
        return False

    block_k = (
        256 if a_is_expanded and num_tokens == 1 and K >= 1024 and N <= 1024 else 128
    )
    block_n = 16 if not a_is_expanded and num_tokens == 1 else 8

    grid = (num_slots, triton.cdiv(N, block_n))
    _fused_mxfp4_moe_gemv_kernel[grid](
        a_2d,
        b,
        b_scale,
        c_2d,
        flat_ids,
        flat_w,
        expert_map if expert_map is not None else flat_ids,
        N,
        K,
        a_2d.stride(0),
        a_2d.stride(1),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b_scale.stride(0),
        b_scale.stride(1),
        b_scale.stride(2),
        c_2d.stride(0),
        c_2d.stride(1),
        top_k=top_k,
        A_IS_EXPANDED=a_is_expanded,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        HAS_EXPERT_MAP=expert_map is not None,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        HALF=half and w1,
        num_warps=1,
    )
    return False


def invoke_fused_mxfp4_moe_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    c: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    top_k_div: int,
    num_valid_tokens: int,
    mul_routed_weight: bool,
    block_size_m: int = 16,
    block_size_n: int = 64,
    block_size_k: int = 64,
    adaptive_tail: bool = False,
    relu2_out: torch.Tensor | None = None,
) -> None:
    """Multiply every routed row by its expert's MXFP4 weights.

    `adaptive_tail` skips 16-row groups of padding. The ids must come from
    `fused_mxfp4_moe_align(topk_ids, 64, ...)` with
    `num_valid_tokens == topk_ids.numel()`. Unsupported shapes ignore it.
    """
    N = b.shape[1]
    K = b.shape[2] * 2
    if b_scale.ndim == 2:
        b_scale = b_scale.view(b.shape[0], N, K // 32)
    em = sorted_token_ids.shape[0]
    c_2d = c.view(-1, N)
    a_2d = a.view(-1, K)
    flat_w = topk_weights.reshape(-1)
    num_warps = 4
    kernel = _fused_mxfp4_moe_gemm_kernel
    if adaptive_tail and _can_use_adaptive_tail(
        a, c, N, K, (block_size_m, block_size_n, block_size_k)
    ):
        kernel = _fused_mxfp4_moe_gemm_adaptive_kernel
        if torch.version.hip and not envs.VLLM_BATCH_INVARIANT:
            from vllm.platforms.rocm import on_gfx1100

            if on_gfx1100() and b.size(0) == 512:
                if N == 768 and b.stride() == (393216, 1, 768):
                    block_size_n = block_size_k = 32
                    num_warps = 1
                elif N == 1024 and b.is_contiguous():
                    block_size_k = 32
    if relu2_out is not None:
        assert relu2_out.is_contiguous() and relu2_out.numel() == c.numel()
        assert kernel is _fused_mxfp4_moe_gemm_adaptive_kernel and N == 1024
    grid = (triton.cdiv(em, block_size_m) * triton.cdiv(N, block_size_n),)
    kernel[grid](
        a_2d,
        b,
        b_scale,
        c_2d,
        flat_w,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        N,
        K,
        em,
        num_valid_tokens,
        a_2d.stride(0),
        a_2d.stride(1),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b_scale.stride(0),
        b_scale.stride(1),
        b_scale.stride(2),
        c_2d.stride(0),
        c_2d.stride(1),
        top_k_div=top_k_div,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        BLOCK_SIZE_M=block_size_m,
        BLOCK_SIZE_N=block_size_n,
        BLOCK_SIZE_K=block_size_k,
        GROUP_SIZE_M=8,
        num_warps=num_warps,
        # Keep the single-wave gfx1100 down projection spill-free.
        **({"num_stages": 1} if num_warps == 1 else {}),
        **({"relu2_ptr": relu2_out} if relu2_out is not None else {}),
    )


def fused_mxfp4_moe_align(
    topk_ids: torch.Tensor,
    block_size_m: int,
    num_experts: int,
    expert_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return moe_align_block_size(topk_ids, block_size_m, num_experts, expert_map)
