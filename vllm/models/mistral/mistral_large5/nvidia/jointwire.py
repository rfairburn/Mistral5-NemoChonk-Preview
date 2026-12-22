# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP4 exchange of Mistral indexer candidates and BF16 attention queries."""

from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

from vllm.distributed.parallel_state import get_dcp_group
from vllm.model_executor.kernels.attention.dsa.dcp_indexer_rocm import (
    ROW_SHARDED_MIN_ROWS,
    select_dcp_candidates,
)
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerPrefillChunkMetadata,
    )


def merge_prefill_candidates(
    packed: torch.Tensor,
    indices: torch.Tensor,
    chunks: list["DeepseekV32IndexerPrefillChunkMetadata"],
    rank: int,
) -> None:
    """Batch adjacent row-sharded merges without changing small-chunk selection."""
    from vllm.model_executor.layers.sparse_attn_indexer import _merge_dcp_packed_rocm

    pos = 0
    while pos < len(chunks):
        start, end = chunks[pos].token_start, chunks[pos].token_end
        pos += 1
        if end - start >= ROW_SHARDED_MIN_ROWS:
            while pos < len(chunks):
                c = chunks[pos]
                if (
                    c.token_start != end
                    or c.token_end - c.token_start < ROW_SHARDED_MIN_ROWS
                ):
                    break
                end = c.token_end
                pos += 1
        _merge_dcp_packed_rocm(
            packed[start:end], indices[start:end], 2048, rank, 4, True
        )


def prefill_merge_interval(
    chunks: list["DeepseekV32IndexerPrefillChunkMetadata"],
) -> int:
    """Overlap batches of large row-sharded merges with later query slices."""
    if len(chunks) < 12:
        return 0
    rows = chunks[0].token_end - chunks[0].token_start
    if not ROW_SHARDED_MIN_ROWS <= rows <= 640:
        return 0
    if not all(
        c.skip_kv_gather and c.token_start == prev.token_end
        for prev, c in zip(chunks, chunks[1:])
    ):
        return 0
    return (2048 + rows - 1) // rows


@contextmanager
def prefill_query_gather(
    query: torch.Tensor,
) -> Generator[tuple[torch.Tensor | None, torch.cuda.Stream | None], None, None]:
    """Gather the query while the indexer scores local keys."""
    from vllm.utils.torch_utils import aux_stream

    comm = getattr(get_dcp_group().device_communicator, "pynccl_comm", None)
    if comm is None or comm.disabled or torch.cuda.is_current_stream_capturing():
        yield None, None
        return
    side = aux_stream()
    if side is None:
        yield None, None
        return
    src = query.contiguous()
    dst = query.new_empty((4, *src.shape))
    main = torch.cuda.current_stream()
    side.wait_stream(main)
    try:
        comm.all_gather(dst, src, stream=side)
        yield dst, side
    finally:
        main.wait_stream(side)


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
