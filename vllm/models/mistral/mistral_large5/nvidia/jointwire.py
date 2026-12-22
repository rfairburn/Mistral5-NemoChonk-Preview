# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exchange DCP4 decode candidates and BF16 queries in one all-gather."""

import torch

from vllm.distributed.parallel_state import get_dcp_group
from vllm.model_executor.kernels.attention.dsa.dcp_indexer_rocm import (
    select_dcp_candidates,
)
from vllm.triton_utils import tl, triton


@triton.jit
def _pack_query_candidates(
    logits, indices, query, words, halves, rows, width, sx, si, sq
):
    off = tl.program_id(0) * 256 + tl.arange(0, 256)
    row, col = off // 2048, off % 2048
    pos = tl.load(indices + row * si + col)
    valid = (pos >= 0) & (pos < width)
    score = tl.load(logits + row * sx + pos, valid, 0.0)
    valid &= tl.abs(score) < float("inf")
    bits = score.to(tl.int32, bitcast=True)
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    # INT32_MIN cannot encode a finite score. All 65536 local IDs remain usable.
    tl.store(words + off, tl.where(valid, ordered, -2147483648))
    tl.store(halves + rows * 4096 + off, pos.to(tl.int16))
    value = tl.load(query + row * sq + col, col < 1024, 0)
    tl.store(halves + rows * 6144 + row * 1024 + col, value, col < 1024)


@triton.jit
def _unpack_query_candidates(words, halves, keys, query, rows):
    off = tl.program_id(0) * 256 + tl.arange(0, 256)
    rank = off // 2048 % 4
    row, col = off // 8192, off % 2048
    base = rank * rows * 3584
    slot = row * 2048 + col
    hi = tl.load(words + base + slot)
    pos = tl.load(halves + 2 * base + rows * 4096 + slot).to(tl.int32) & 65535
    token_id = pos * 4 + rank
    key = (hi.to(tl.int64) << 32) | (0xFFFFFFFF - token_id.to(tl.int64))
    tl.store(keys + off, tl.where(hi == -2147483648, -9223372036854775808, key))
    value = tl.load(halves + 2 * base + rows * 6144 + row * 1024 + col, col < 1024, 0)
    tl.store(query + row * 4096 + rank * 1024 + col, value, col < 1024)


def gather_query_candidates(
    logits: torch.Tensor, indices: torch.Tensor, query: torch.Tensor
) -> torch.Tensor | None:
    """Merge the local top-k in place and return all query heads, or decline."""
    rows = logits.shape[0]
    if not (
        0 < rows <= 16
        and 0 < logits.shape[1] <= 65536
        and logits.dtype == torch.float32
        and indices.shape == (rows, 2048)
        and indices.dtype == torch.int32
        and query.shape == (rows, 1024)
        and query.dtype == torch.bfloat16
        and logits.device == indices.device == query.device
        and logits.stride(1) == indices.stride(1) == query.stride(1) == 1
    ):
        return None
    # Per rank: 2048 FP32 score keys, 2048 uint16 positions and 1024 BF16
    # query elements per row, each section contiguous across all rows.
    send = indices.new_empty((rows, 3584))
    _pack_query_candidates[(rows * 8,)](
        logits,
        indices,
        query.view(torch.int16),
        send,
        send.view(torch.int16),
        rows,
        logits.shape[1],
        logits.stride(0),
        indices.stride(0),
        query.stride(0),
    )
    recv = get_dcp_group().all_gather(send, dim=0)
    keys = indices.new_empty((rows, 8192), dtype=torch.int64)
    gathered = query.new_empty((rows, 4096))
    _unpack_query_candidates[(rows * 32,)](
        recv, recv.view(torch.int16), keys, gathered.view(torch.int16), rows
    )
    select_dcp_candidates(keys, indices)
    return gathered
