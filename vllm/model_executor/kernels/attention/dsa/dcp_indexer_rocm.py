# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm DCP candidates ordered by descending FP32 score, then ascending token id."""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import (
    dcp_local_to_global_index,
)

FP8_DTYPE = current_platform.fp8_dtype()
ROW_SHARDED_MIN_ROWS = 256


@triton.jit
def _pack_candidates_kernel(
    logits,
    indices,
    row_starts,
    output,
    rank,
    rows,
    k: tl.constexpr,
    width,
    logits_stride0,
    logits_stride1: tl.constexpr,
    indices_stride0: tl.constexpr,
    indices_stride1: tl.constexpr,
    starts_stride: tl.constexpr,
    world_size: tl.constexpr,
    interleave: tl.constexpr,
    has_offsets: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = offsets // k, offsets % k
    mask = row < rows
    local = tl.load(
        indices + row * indices_stride0 + col * indices_stride1,
        mask=mask,
        other=-1,
    ).to(tl.int64)
    column = local
    if has_offsets:
        column += tl.load(row_starts + row * starts_stride, mask=mask, other=0)
    valid = mask & (local >= 0) & (column >= 0) & (column < width)
    score = tl.load(
        logits + row * logits_stride0 + column * logits_stride1,
        mask=valid,
        other=float("nan"),
    )
    valid &= tl.abs(score) < float("inf")
    bits = score.to(tl.int32, bitcast=True).to(tl.int64)
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    ordered = tl.where(bits < 0, ~bits, bits ^ 0x80000000) - 0x80000000
    global_ids = dcp_local_to_global_index(local, rank, world_size, interleave)
    packed = (ordered << 32) | (0xFFFFFFFF - global_ids)
    tl.store(output + offsets, tl.where(valid, packed, -9223372036854775808), mask)


def pack_dcp_candidates(
    logits: torch.Tensor,
    indices: torch.Tensor,
    rank: int,
    world_size: int,
    interleave: int,
    row_starts: torch.Tensor | None = None,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack each local candidate into one sortable int64 collective element."""
    assert logits.dtype == torch.float32 and indices.dtype == torch.int32
    assert 0 <= rank < world_size and interleave > 0
    invalid = torch.iinfo(torch.int64).min
    if output is None:
        if logits.shape[1] == 0:
            return torch.full_like(indices, invalid, dtype=torch.int64)
        output = torch.empty(indices.shape, dtype=torch.int64, device=indices.device)
    else:
        assert output.shape == indices.shape and output.is_contiguous()
        assert output.device == indices.device and output.dtype == torch.int64
        if logits.shape[1] == 0:
            return output.fill_(invalid)
    if output.numel() == 0:
        return output
    _pack_candidates_kernel[(triton.cdiv(output.numel(), 256),)](
        logits,
        indices,
        row_starts if row_starts is not None else logits,
        output,
        rank,
        *indices.shape,
        logits.shape[1],
        *logits.stride(),
        *indices.stride(),
        row_starts.stride(0) if row_starts is not None else 0,
        world_size,
        interleave,
        row_starts is not None,
        BLOCK=256,
    )
    return output


@triton.jit
def _decode_selected_candidates(
    Keys,
    Output,
    Width: tl.constexpr,
    Count: tl.constexpr,
    KS: tl.constexpr,
    OS: tl.constexpr,
    OCOL: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    keys = tl.load(Keys + row * KS + col, col < Count, other=-9223372036854775808)
    ids = 0xFFFFFFFF - (keys & 0xFFFFFFFF)
    ids = tl.where(keys != -9223372036854775808, ids, -1)
    tl.store(Output + row * OS + col * OCOL, ids, col < Width)


@triton.jit
def _sample_sorted(packed, ordered, samples):
    row = tl.program_id(0)
    pos = tl.arange(0, 2048)
    keys = tl.sort(tl.load(packed + row * 2048 + pos), descending=True)
    tl.store(ordered + row * 2048 + pos, keys)
    tl.store(samples + row * 32 + pos // 64, keys, pos % 64 == 63)


@triton.jit
def _candidate_tail(ordered, samples, prefix, tail, rows, rank):
    row = tl.program_id(0)
    pos = tl.arange(0, 128)
    owner = pos // 32
    keys = tl.load(samples + (owner * rows + row) * 32 + pos % 32)
    sorted_keys = tl.sort(keys, descending=True)
    bound = tl.max(tl.where(pos == 28, sorted_keys, -9223372036854775808), 0)
    above = keys > bound
    ties = keys == bound
    left = 29 - tl.sum(above.to(tl.int32), 0)
    keep = above | (ties & (tl.cumsum(ties.to(tl.int32), 0) <= left))
    skip = 64 * tl.sum((keep & (owner == rank)).to(tl.int32), 0)
    tl.store(prefix + row, skip)
    offset = tl.arange(0, 256)
    values = tl.load(ordered + row * 2048 + skip + offset, offset < 192, 0)
    tl.store(tail + row * 192 + offset, values, offset < 192)


@triton.jit
def _selected_cutoff(exchange, bounds, local):
    row = tl.program_id(0)
    pos = tl.arange(0, 1024)
    keys = tl.load(
        exchange + (pos // 192 * local + row) * 192 + pos % 192,
        pos < 768,
        -9223372036854775808,
    )
    ordered = tl.sort(keys, descending=True)
    cutoff = tl.max(tl.where(pos == 191, ordered, -9223372036854775808), 0)
    tl.store(bounds + 2 * row, cutoff)
    tl.store(bounds + 2 * row + 1, 192 - tl.sum((keys > cutoff).to(tl.int32), 0))


@triton.jit
def _select_owned(packed, bounds, prefix, out, K: tl.constexpr):
    row = tl.program_id(0)
    pos = tl.arange(0, K)
    keys = tl.load(packed + row * K + pos)
    cutoff = tl.load(bounds + 2 * row)
    count = tl.load(bounds + 2 * row + 1)
    # Valid packed keys include the global ID, so only one rank can own a tie.
    above = (keys > cutoff).to(tl.int32)
    equal = (keys == cutoff) & (keys != -9223372036854775808)
    # Cutoff copies in the guaranteed prefix were not in the exchange.
    num_above = tl.sum(above, 0)
    count += tl.maximum(tl.load(prefix + row) - num_above, 0)
    # Keep the large-row topk order: strict winners, then cutoff copies.
    first = tl.cumsum(above, axis=0)
    ties = tl.cumsum(equal.to(tl.int32), axis=0)
    slot = tl.where(above != 0, first, num_above + ties) - 1
    keep = (above != 0) | (equal & (ties <= count))
    tl.store(out + row * K + slot, (~keys).to(tl.int32), keep)


def _merge_owned(packed: torch.Tensor, out: torch.Tensor, comm) -> None:
    """Find the exact DCP4 cutoff from 32 samples and 192 more keys per rank.

    Sample every 64th key in each descending list. The 29th largest sample
    ranks at most 29*64 + 3*63 = 2045 globally, with ties in rank/slot order.
    Its 29 complete blocks are guaranteed winners. For the remaining 192
    winners only the next 192 keys from each rank can matter.
    """
    rows, k = packed.shape
    assert k == 2048 and rows % 4 == 0
    local = rows // 4
    ordered = torch.empty_like(packed)
    sample = packed.new_empty((rows, 32))
    samples = packed.new_empty((4 * rows, 32))
    _sample_sorted[(rows,)](packed, ordered, sample, num_warps=8)
    comm.all_gather(samples, sample)
    prefix = out.new_empty((rows,))
    tail = packed.new_empty((rows, 192))
    _candidate_tail[(rows,)](
        ordered, samples, prefix, tail, rows, comm.rank, num_warps=4
    )
    exchange = torch.empty_like(tail)
    splits = [local] * 4
    comm.all_to_all_single(exchange, tail, splits, splits)
    cutoff = packed.new_empty((local, 2))
    bounds = packed.new_empty((rows, 2))
    _selected_cutoff[(local,)](exchange, cutoff, local, num_warps=8)
    comm.all_gather(bounds, cutoff)
    out.fill_(-1)
    _select_owned[(rows,)](packed, bounds, prefix, out, k, num_warps=8)


def row_sharded_merge(
    packed: torch.Tensor, out: torch.Tensor, comm, *, owned_only: bool = False
) -> None:
    if owned_only:
        _merge_owned(packed, out, comm)
        return
    rows, k = packed.shape
    local = rows // 4
    exchange = torch.empty_like(packed)
    splits = [local] * 4
    comm.all_to_all_single(exchange, packed, splits, splits)
    candidates = exchange.view(4, local, k).transpose(0, 1).reshape(local, 4 * k)
    selected = torch.empty((local, k), device=out.device, dtype=out.dtype)
    select_dcp_candidates(candidates, selected)
    comm.all_gather(out, selected)


def select_dcp_candidates(gathered: torch.Tensor, out: torch.Tensor) -> None:
    """Select global candidates without floating-point conversion of token ids.

    The selected set follows the packed (score, token id) order, but the ids are
    written in no particular order within a row.
    """
    if not out.numel():
        return
    count = min(out.shape[1], gathered.shape[1])
    if count == 0:
        out.fill_(-1)
        return
    keys = gathered.topk(count, dim=-1, sorted=False).values
    _decode_selected_candidates[(out.shape[0], triton.cdiv(out.shape[1], 256))](
        keys,
        out,
        out.shape[1],
        count,
        keys.stride(0),
        out.stride(0),
        out.stride(1),
        B=256,
    )
