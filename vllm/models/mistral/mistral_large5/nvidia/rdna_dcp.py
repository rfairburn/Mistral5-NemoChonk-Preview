# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Single-gather DCP combine for small ML5 target decodes on gfx1100."""

import functools
import os
from typing import TYPE_CHECKING

import torch

from vllm.config import CUDAGraphMode
from vllm.distributed import get_dcp_group, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.dcp import MLADCPManager, cp_lse_ag_out_rs

from .rdna_handoff import _add_bf16
from .routed_moe_overlap import _captures_whole_forward

if TYPE_CHECKING:
    from .rdna_handoff import DecodeReduction


@triton.jit
def _dcp_pack(Output, LSE, Packed, PackedLSE, n):
    # n heads of 256 BF16 outputs, then their n FP32 LSEs: 258 BF16 slots per head.
    pid = tl.program_id(0)
    i = pid * 256 + tl.arange(0, 256)
    tl.store(Packed + i, tl.load(Output + i))
    tl.store(PackedLSE + n * 128 + pid, tl.load(LSE + pid))


@triton.jit
def _dcp_sum(Parts, LSE, Result, rank, rows, BLOCK: tl.constexpr):
    start = tl.program_id(0) * BLOCK
    i = tl.arange(0, BLOCK)
    # Map this rank's four heads per row to the gathered 16.
    local = start // 256
    head = local // 4 * 16 + rank * 4 + local % 4
    n = rows * 16
    lse = tl.load(LSE + tl.arange(0, 4) * (n * 129) + n * 128 + head)
    lse = tl.where((lse != lse) | (lse == float("inf")), -float("inf"), lse)
    peak = tl.max(lse, axis=0)
    peak = tl.where(peak == -float("inf"), 0.0, peak)
    total = tl.log(tl.sum(tl.exp(lse - peak), axis=0)) + peak
    acc = tl.full((BLOCK,), 0.0, tl.bfloat16)
    # RCCL's ring ends each reduce-scatter chunk on its owner.
    for j in tl.static_range(1, 5):
        src = (rank + j) & 3
        diff = tl.load(LSE + src * (n * 129) + n * 128 + head) - total
        diff = tl.where((diff != diff) | (diff == float("inf")), -float("inf"), diff)
        factor = tl.exp(diff)
        x = tl.load(Parts + src * (n * 258) + head * 256 + start % 256 + i)
        y = tl.where(factor == 0.0, 0.0, x * factor).to(tl.bfloat16)
        if j == 1:  # noqa: SIM108 (a constexpr branch)
            acc = y
        else:
            acc = _add_bf16(y.to(tl.float32), acc.to(tl.float32))
    tl.store(Result + start + i, acc)


def pack(out: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
    n = lse.numel()
    packed = out.new_empty(n * 258)
    _dcp_pack[(n,)](out, lse, packed, packed.view(torch.float32), n, num_warps=4)
    return packed


def join(parts: torch.Tensor, rank: int) -> torch.Tensor:
    """Correct and sum the partials `[4, packed]` for this rank's four heads."""
    rows = parts.size(1) // (16 * 258)
    result = parts.new_empty((rows, 4, 256))
    _dcp_sum[(result.numel() // 128,)](
        parts, parts.view(torch.float32), result, rank, rows, 128, num_warps=2
    )
    return result


def combine(comm, out: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
    """Match `cp_lse_ag_out_rs` for `[rows, 16, 256]` outputs with one gather."""
    packed = pack(out, lse)
    parts = packed.new_empty((4, packed.numel()))
    comm.all_gather(parts, packed)
    return join(parts, comm.rank)


def calibrate(tp_comm, sizes: tuple[int, ...], probes):
    """Return the DCP communicator, its handle and the row counts that match the
    stock combine on all ranks. Issue no DCP collective unless all ranks can."""
    group = get_dcp_group()
    comm = getattr(group.device_communicator, "pynccl_comm", None)
    incompatible = (
        group.ranks != get_tp_group().ranks
        or comm is None
        or comm.disabled
        or comm.world_size != 4
        or comm.rank != group.rank_in_group
        or comm.device != tp_comm.device
        or comm.nccl_version != 23004
        or os.getenv("NCCL_TUNER_PLUGIN") != "none"
        or bool(comm._stream_comms)
    )
    bad = torch.full(
        (len(sizes),), int(incompatible), device=tp_comm.device, dtype=torch.int32
    )
    if tp_comm.all_reduce(bad).any().item():
        return None
    assert comm is not None
    for miss, rows in zip(bad.unbind(), sizes, strict=True):
        out = torch.empty((rows, 16, 256), device=bad.device, dtype=torch.bfloat16)
        lse = torch.zeros((rows, 16), device=bad.device, dtype=torch.float32)
        for values in probes:
            out.fill_(values[comm.rank])
            result = combine(comm, out, lse)
            # The stock combine corrects `out` in place.
            ref = cp_lse_ag_out_rs(out, lse, group)
            miss.add_((result.view(torch.int16) != ref.view(torch.int16)).any())
    misses = tp_comm.all_reduce(bad).tolist()
    matched = tuple(m for m, n in zip(sizes, misses, strict=True) if not n)
    return comm, comm.comm, matched


def try_combine(
    plan: "DecodeReduction",
    manager: MLADCPManager,
    out: torch.Tensor,
    lse: torch.Tensor,
) -> torch.Tensor | None:
    """Combine a calibrated FULL-graph decode, or return None for the stock path."""
    if plan.dcp is None:
        return None
    comm, handle, matched = plan.dcp
    rows = out.size(0)
    if (
        rows in matched
        and manager.group is get_dcp_group()
        and getattr(manager.group.device_communicator, "pynccl_comm", None) is comm
        and not comm.disabled
        and comm.comm is handle
        and not comm._stream_comms
        and isinstance(manager.combine, functools.partial)
        and manager.combine.func is cp_lse_ag_out_rs
        and manager.is_lse_base_on_e
        and out.shape == (rows, 16, 256)
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
        and lse.shape == (rows, 16)
        and lse.dtype == torch.float32
        and lse.is_contiguous()
        and _captures_whole_forward()
        and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
    ):
        return combine(comm, out, lse)
    return None
