# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Three-stream ML5 residual handoff to the next GDP block on gfx1100."""

import os

import torch

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import current_stream

logger = init_logger(__name__)

_MIXED_ROWS = (8067, 8070, 8073)
_GDP_ROWS = (8064, *_MIXED_ROWS)
_DECODE_ROWS = (3, 5, 6, 9, 12)
# Distinguish all four-input BF16 addition trees at every position.
_PROBES = (
    (238, 172, 103, -99),
    (-197, 117, 232, 222),
    (132, 245, -54, -229),
    (-228, 182, 203, 81),
)
_PREFIX = 1 << 23  # Two full four-rank SIMPLE loops in BF16 elements.


def make_mixer_stream(dcp_size: int) -> torch.cuda.Stream:
    """With static HIP queues, avoid serializing the mixer on the main queue."""
    if (
        dcp_size != 4
        or os.getenv("DEBUG_HIP_DYNAMIC_QUEUES") != "0"
        or not hasattr(torch.ops._rocm_C, "ml5_sample_queue_rdna3")
    ):
        return torch.cuda.Stream()

    sample = torch.ops._rocm_C.ml5_sample_queue_rdna3
    main = torch.cuda.current_stream()
    arch = torch.cuda.get_device_properties(main.device).gcnArchName
    if arch.partition(":")[0] != "gfx1100" or torch.cuda.is_current_stream_capturing():
        return torch.cuda.Stream()
    ids = torch.zeros(2, dtype=torch.int64, device=main.device)
    sample(ids[:1])
    first = torch.cuda.Stream(device=main.device)
    for i in range(8):
        side = first if i == 0 else torch.cuda.Stream(device=main.device)
        side.wait_stream(main)
        try:
            with torch.cuda.stream(side):
                sample(ids[1:])
        finally:
            main.wait_stream(side)
        if ((ids[0] != ids[1]) & (ids != 0).all()).item():
            return side

    logger.warning_once(
        "No distinct HIP queue found for the ML5 mixer; using the first stream."
    )
    return first


def _channel_start(rows: int) -> int:
    # Round half the elements up to RCCL's 8 KiB all-reduce cell boundary.
    return ((rows * 1536 + 4095) // 4096) * 4096


@triton.jit
def _add_bf16(x, y):
    # Match RCCL's float add and HIP BF16 rounding, including NaN payloads.
    bits = (x + y).to(tl.uint32, bitcast=True)
    finite = (bits & 0x7F800000) != 0x7F800000
    rounded = bits + 32767 + ((bits >> 16) & 1)
    high = tl.where(finite, rounded, bits) >> 16
    raw = x.to(tl.uint32, bitcast=True) >> 16
    high = tl.where((raw & 0x7FFF) > 0x7F80, raw | 64, high)
    return high.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _ring_sum(Parts, Output, rank, rows, cut, stride):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    pos = rank * (2048 * 3072) + i
    offset = tl.where(pos < cut, pos, pos - cut)
    # Each channel ends with four equal chunks after two full SIMPLE loops.
    prefix: tl.constexpr = 1 << 23
    tail = tl.where(pos < cut, cut, rows * 3072 - cut) - prefix
    phase = tl.where(offset < prefix, offset >> 20, (offset - prefix) // (tail // 4))
    acc = tl.load(Parts + ((phase + 1) & 3) * stride + i)
    for j in tl.static_range(2, 5):
        x = tl.load(Parts + ((phase + j) & 3) * stride + i)
        acc = _add_bf16(x.to(tl.float32), acc.to(tl.float32))
    tl.store(Output + i, acc)


def _combine(parts: torch.Tensor, rank: int | None, rows: int) -> torch.Tensor:
    if rank is None:
        assert parts.shape == (4, rows, 3072) and rows in (*_GDP_ROWS, 8192)
        rank = 0
        result = parts.new_empty((rows, 3072))
    else:
        result = parts.new_empty((2048, 3072))
    _ring_sum[(result.numel() // 1024,)](
        parts, result, rank, rows, _channel_start(rows), parts.stride(0), num_warps=4
    )
    return result


def local_shared(x: torch.Tensor, shared, rank: int) -> torch.Tensor:
    """Evaluate all four TP partials on one contiguous owner interval."""
    local = x[rank * 2048 : (rank + 1) * 2048]
    if local.size(0) < 2048:
        local = torch.nn.functional.pad(local, (0, 0, 0, 2048 - local.size(0)))
    up = shared.w1.weight.view(4, 1024, 3072)
    down = shared.w2.weight.chunk(4, dim=1)
    y = torch.bmm(local.expand(4, -1, -1), up.mT)
    h = torch.ops.vllm.mistral_large5_clamped_relu2(y, shared.clamp_scale)
    # Keep the full-height GEMM's accumulation order on gfx1100.
    h = torch.nn.functional.pad(h, (0, 0, 0, 512))
    parts = x.new_empty((4, 2560, 3072))
    for j in range(4):
        torch.mm(h[j], down[j].t(), out=parts[j])
    return _combine(parts, rank, x.size(0))


def _project_stripe(normed, projection, qkv, j, stride):
    x = normed.view(4, 4, stride, 3072)[:, j]
    dst = qkv.view(4, 4, stride, 4608)[:, j]
    torch.bmm(x, projection.t().expand(4, -1, -1), out=dst)


@triton.jit
def _decode_sum(parts, result, SIZE: tl.constexpr, CUT: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * 256 + tl.arange(0, 256)
    # Each RCCL channel runs one ring loop of four equal chunks.
    first = pid // (CUT // 1024) + 1
    if CUT < SIZE:
        second = (pid - CUT // 256) // ((SIZE - CUT) // 1024) + 1
        first = tl.where(pid < CUT // 256, first, second)
    y = tl.load(parts + (first & 3) * SIZE + i)
    for j in tl.static_range(1, 4):
        x = tl.load(parts + ((first + j) & 3) * SIZE + i)
        y = _add_bf16(x.to(tl.float32), y.to(tl.float32))
    tl.store(result + i, y)


class DecodeReduction:
    """Gather and sum small decode partials in the calibrated RCCL order."""

    def __init__(self) -> None:
        # Communicator, its handle and the row counts that match on all ranks.
        self.ready = None
        self.dcp = None

    @staticmethod
    def join(parts: torch.Tensor, dst: torch.Tensor) -> None:
        rows, size = dst.size(0), dst.numel()
        # RCCL reduces three and five rows on a single channel.
        cut = size if rows in (3, 5) else _channel_start(rows)
        _decode_sum[(size // 256,)](parts, dst, size, cut, num_warps=4)

    @classmethod
    def reduce(cls, comm, src: torch.Tensor, dst: torch.Tensor) -> None:
        rows = src.size(0)
        assert rows in _DECODE_ROWS and src.shape == dst.shape == (rows, 3072)
        assert src.dtype == dst.dtype == torch.bfloat16
        assert src.is_contiguous() and dst.is_contiguous()
        parts = src.new_empty((4, rows, 3072))
        comm.all_gather(parts, src)
        cls.join(parts, dst)

    def calibrate(self, comm, side: torch.cuda.Stream) -> None:
        from .model import _pynccl_only
        from .rdna_dcp import calibrate

        bad = torch.full(
            (len(_DECODE_ROWS),),
            int(not _pynccl_only() or comm.rank != get_tp_group().rank_in_group),
            device=comm.device,
            dtype=torch.int32,
        )
        if comm.all_reduce(bad).any().item():
            return
        main = current_stream()
        for stream in (main, side):
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                for miss, rows in zip(bad.unbind(), _DECODE_ROWS, strict=True):
                    x = torch.empty(
                        (rows, 3072), device=comm.device, dtype=torch.bfloat16
                    )
                    dst = torch.empty_like(x)
                    for values in _PROBES:
                        x.fill_(values[comm.rank])
                        ref = comm.all_reduce(x)
                        self.reduce(comm, x, dst)
                        miss.add_(
                            (dst.view(torch.int16) != ref.view(torch.int16)).any()
                        )
            main.wait_stream(stream)
        misses = comm.all_reduce(bad).tolist()
        matched = tuple(m for m, n in zip(_DECODE_ROWS, misses, strict=True) if not n)
        self.ready = (comm, comm.comm, matched)
        self.dcp = calibrate(comm, _DECODE_ROWS, _PROBES)

    def supports(self, comm, x: torch.Tensor, width: int = 3072) -> bool:
        rows = x.size(0)
        if rows not in _DECODE_ROWS:
            return False
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context

        from .model import _pynccl_only
        from .routed_moe_overlap import _captures_whole_forward

        return (
            self.ready is not None
            and self.ready[0] is comm
            and not comm.disabled
            and self.ready[1] is comm.comm
            and rows in self.ready[2]
            and not comm._stream_comms
            and x.shape == (rows, width)
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and _captures_whole_forward()
            and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
            and _pynccl_only()
        )


class GDPOutput:
    """Gather narrow GDP inputs instead of reducing the projected outputs."""

    def __init__(self) -> None:
        self.tested = False
        self.ready = None
        self.decode: DecodeReduction | None = None
        self.rows: tuple[int, ...] = _GDP_ROWS
        self.weights: dict[str, torch.Tensor | None] = {}

    def invalidate(self) -> None:
        self.weights.clear()
        self.ready = None
        if self.decode is not None:
            self.decode.ready = self.decode.dcp = None

    @staticmethod
    def _partials(x, weight, comm):
        gathered = x.new_empty((4, x.size(0), 384))
        comm.all_gather(gathered, x.contiguous())
        return torch.bmm(gathered, weight.mT)

    def _calibrate(self, comm) -> None:
        from .model import _pynccl_only

        self.tested = True
        if comm is None or comm.disabled:
            return
        ok = (
            _pynccl_only()
            and comm.world_size == 4
            and comm.nccl_version == 23004
            and os.getenv("NCCL_TUNER_PLUGIN") == "none"
            and not comm._stream_comms
            and comm.rank == get_tp_group().rank_in_group
        )
        bad = torch.full((1,), int(not ok), device=comm.device, dtype=torch.int32)
        if comm.all_reduce(bad).item():
            return
        for m in self.rows:
            parts = torch.empty((4, m, 3072), device=comm.device, dtype=torch.bfloat16)
            for values in _PROBES:
                for part, value in zip(parts, values, strict=True):
                    part.fill_(value)
                ref = get_tp_group().all_reduce(parts[comm.rank])
                bad.add_((_combine(parts, None, m) != ref).any())
            del part, parts, ref
        if not comm.all_reduce(bad).item():
            self.ready = (comm, comm.comm, current_stream())

    def _check_layer(self, proj, comm) -> torch.Tensor | None:
        w = proj.weight
        ok = (
            w.shape == (3072, 384)
            and w.dtype == torch.bfloat16
            and w.is_contiguous()
            and w.device == comm.device
            and proj.input_is_parallel
            and proj.bias is None
            and proj.tp_rank == comm.rank
        )
        bad = torch.full((1,), int(not ok), device=comm.device, dtype=torch.int32)
        if comm.all_reduce(bad).item():
            return None
        weight = w.new_empty((4, 3072, 384))
        comm.all_gather(weight, w)
        gen = torch.Generator(device=w.device).manual_seed(536 + comm.rank)
        x = w.new_empty((8192, 384)).normal_(generator=gen)
        for m in self.rows:
            parts = self._partials(x[:m], weight, comm)
            local = proj.quant_method.apply(proj, x[:m], bias=None)
            ref = get_tp_group().all_reduce(local)
            result = _combine(parts, None, m)
            bad.add_((result.view(torch.int16) != ref.view(torch.int16)).any())
            for block, src in zip(parts.split(512, 1), local.split(512), strict=True):
                peer = torch.empty_like(block, memory_format=torch.contiguous_format)
                comm.all_gather(peer, src)
                bad.add_((block.view(torch.int16) != peer.view(torch.int16)).any())
            del block, parts, src, local, ref, result
        return None if comm.all_reduce(bad).item() else weight

    def project(self, layer, x: torch.Tensor, profile: bool) -> torch.Tensor | None:
        m = x.size(0)
        if (
            m in _DECODE_ROWS
            and self.decode is not None
            and self.weights.get(layer.prefix) is not None
        ):
            comm = getattr(get_tp_group().device_communicator, "pynccl_comm", None)
            if not self.decode.supports(comm, x, width=384):
                return None
            proj = layer.o_proj
            partial = proj.quant_method.apply(proj, x, bias=None)
            result = torch.empty_like(partial)
            self.decode.reduce(comm, partial, result)
            return result
        if m not in self.rows and not (profile and m == 8192):
            return None
        if torch.cuda.is_current_stream_capturing():
            return None
        comm = getattr(get_tp_group().device_communicator, "pynccl_comm", None)
        if profile and m == 8192 and not self.tested:
            self._calibrate(comm)
        if (
            self.ready is None
            or comm is not self.ready[0]
            or comm.disabled
            or comm.comm is not self.ready[1]
            or comm._stream_comms
            or current_stream() != self.ready[2]
        ):
            return None
        key = layer.prefix
        if profile and m == 8192:
            if key not in self.weights:
                self.weights[key] = self._check_layer(layer.o_proj, comm)
            return None
        weight = self.weights.get(key)
        if weight is None or x.shape != (m, 384) or x.dtype != torch.bfloat16:
            return None
        parts = self._partials(x, weight, comm)
        return _combine(parts, None, m)


class MixedReduction:
    """Validate the two-channel split once on the model's profile run."""

    def __init__(self) -> None:
        self.tested = False
        self.ready = None
        self.local = False
        self.output = GDPOutput()

    @staticmethod
    def reduce(
        comm, src: torch.Tensor, dst: torch.Tensor
    ) -> tuple[torch.cuda.Event, ...]:
        p, c = _PREFIX, _channel_start(src.size(0))
        x, y = src.view(-1), dst.view(-1)
        side = torch.cuda.current_stream()
        comm.all_reduce(x[:p], y[:p], stream=side)
        first = side.record_event()
        comm.all_reduce(x[c : c + p], y[c : c + p], stream=side)
        second = side.record_event()
        # Preserve both partial loops' chunk boundaries and BF16 addition order.
        tail = comm.all_reduce(torch.cat((x[p:c], x[c + p :])), stream=side)
        y[p:c].copy_(tail[: c - p])
        y[c + p :].copy_(tail[c - p :])
        return first, second, side.record_event()

    def calibrate(self, comm, side: torch.cuda.Stream) -> None:
        if torch.cuda.is_current_stream_capturing():
            return
        self.tested = True
        incompatible = (
            comm.world_size != 4
            or comm.nccl_version != 23004
            or os.getenv("NCCL_TUNER_PLUGIN") != "none"
            or bool(comm._stream_comms)
        )
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            bad = torch.full(
                (1,), int(incompatible), device=comm.device, dtype=torch.int32
            )
            if comm.all_reduce(bad, stream=side).item():
                return
            x = torch.empty((8192, 3072), device=comm.device, dtype=torch.bfloat16)
            full, split = torch.empty_like(x), torch.empty_like(x)
            local_bad = torch.zeros_like(bad)
            parts = x.view(4, 2048, 3072)
            for rows in _MIXED_ROWS:
                for values in _PROBES:
                    src = x[:rows].fill_(values[comm.rank])
                    comm.all_reduce(src, full[:rows], stream=side)
                    self.reduce(comm, src, split[:rows])
                    bad.add_((full[:rows] != split[:rows]).any())
                    for part, value in zip(parts, values, strict=True):
                        part.fill_(value)
                    result = _combine(parts, comm.rank, rows)
                    ref = full[:rows][comm.rank * 2048 : (comm.rank + 1) * 2048]
                    local_bad.add_((result[: len(ref)] != ref).any())
            if not comm.all_reduce(bad, stream=side).item():
                self.ready = (comm, comm.comm, side)
                self.local = not comm.all_reduce(local_bad, stream=side).item()
        if self.output.decode is not None:
            self.output.decode.calibrate(comm, side)

    def check_layer(self, shared, projection: torch.Tensor) -> bool:
        """Check replication and GEMM plans during the profile run only."""
        from .model import _shared_tp

        assert self.ready is not None
        comm = self.ready[0]
        w1, w2 = shared.w1.weight, shared.w2.weight
        ok = (
            w1.shape == (4096, 3072)
            and w2.shape == (3072, 4096)
            and w1.is_contiguous()
            and w2.is_contiguous()
            and w1.dtype == w2.dtype == projection.dtype == torch.bfloat16
            and projection.shape == (4608, 3072)
            and projection.stride() == (3136, 1)
            and shared.clamp_scale == 16.0
        )
        bad = torch.full((1,), int(not ok), dtype=torch.int32, device=comm.device)
        if comm.all_reduce(bad).item():
            return False

        def compare(a, b):
            bad.add_((a.view(torch.int16) != b.view(torch.int16)).any())

        for weight in (w1, w2):
            replica = torch.empty_like(weight)
            comm.all_gather(replica, weight.chunk(4)[comm.rank])
            compare(replica, weight)
        del replica

        gen = torch.Generator(device=comm.device).manual_seed(0)
        x = w1.new_empty((8192, 3072)).normal_(generator=gen)
        qkv = x.new_empty((8192, 4608))
        for j in range(4):
            _project_stripe(x, projection, qkv, j, 512)
        for rows in self.output.rows:
            if rows == 8064:
                continue
            compare(
                qkv[:rows],
                torch.ops.vllm.rocm_unquantized_gemm(x[:rows], projection, None),
            )
        del qkv
        for rows in _MIXED_ROWS:
            partial = _shared_tp(x[:rows], w1, w2, comm.rank, shared.clamp_scale)
            ref = comm.all_reduce(partial)
            local = local_shared(x[:rows], shared, comm.rank)
            for j, send in enumerate(local.chunk(4)):
                stripe = torch.empty_like(local)
                comm.all_gather(stripe, send)
                for rank, block in enumerate(stripe.chunk(4)):
                    start = rank * 2048 + j * 512
                    valid = ref[start : start + 512]
                    compare(block[: len(valid)], valid)
            del partial, ref, valid
        return not comm.all_reduce(bad).item()

    def supports(
        self, comm, side: torch.cuda.Stream, src: torch.Tensor, *, stripe=False
    ) -> bool:
        return (
            self.ready is not None
            and self.ready[0] is comm
            and self.ready[1] is comm.comm
            and self.ready[2] is side
            and not comm._stream_comms
            and src.size(0) in ((8192,) if stripe else _MIXED_ROWS)
            and src.size(1) == 3072
            and src.dtype == torch.bfloat16
            and not torch.cuda.is_current_stream_capturing()
        )


@triton.jit
def _piece(
    S,
    R0,
    M,
    W0,
    R1,
    Y,
    Z,
    W1,
    D,
    A,
    B,
    i,
    o,
    offset,
    WRITE: tl.constexpr,
    TWO: tl.constexpr,
):
    mixer = tl.load(M + o).to(tl.float32)
    s = o + i * 6144
    if WRITE:
        update = tl.load(Y + o).to(tl.float32) + tl.load(Z + o + offset).to(tl.float32)
    prev = tl.full((1024,), 0.0, tl.float32)
    lhs = tl.full((1024,), 0.0, tl.float32)
    rhs = tl.full((1024,), 0.0, tl.float32)
    for k in tl.static_range(3):
        old = tl.load(S + s + k * 3072).to(tl.float32)
        val = tl.fma(
            mixer,
            2.0 * tl.sigmoid(tl.load(W0 + k)),
            old * (1.0 - 0.1 * tl.sigmoid(-tl.load(R0 + k))),
        )
        if WRITE:
            val = tl.fma(
                update,
                2.0 * tl.sigmoid(tl.load(W1 + k)),
                val * (1.0 - 0.1 * tl.sigmoid(-tl.load(R1 + k))),
            )
            tl.store(D + s + k * 3072, val)
            # Only the second write is rounded before the next block reads it.
            val = val.to(tl.bfloat16).to(tl.float32)
        if k == 0:
            prev = val
            lhs = val * tl.sigmoid(tl.load(A + k))
        else:
            lhs += val * tl.sigmoid(tl.load(A + k))
            if TWO:
                if k == 1:
                    rhs = tl.fma(
                        prev, tl.sigmoid(tl.load(B)), val * tl.sigmoid(tl.load(B + k))
                    )
                else:
                    rhs = tl.fma(val, tl.sigmoid(tl.load(B + k)), rhs)
    return lhs, rhs


@triton.jit
def _emit(x, y, z, i, G, Out):
    # Match the compiled three-term norm reduction and its rounding order.
    sq = tl.fma(z, z, tl.fma(y, y, x * x))
    n = tl.sum(sq, 0)
    inv = tl.rsqrt(n / 3072.0 + 1.0e-5)
    col = tl.arange(0, 1024)
    tl.store(Out + 3072 * i + col, x * inv * tl.load(G + col).to(tl.float32))
    tl.store(
        Out + 3072 * i + 1024 + col, y * inv * tl.load(G + 1024 + col).to(tl.float32)
    )
    tl.store(
        Out + 3072 * i + 2048 + col, z * inv * tl.load(G + 2048 + col).to(tl.float32)
    )


@triton.jit
def _wide_read(
    S,
    R0,
    M,
    W0,
    R1,
    Y,
    Z,
    W1,
    D,
    A,
    B,
    G,
    H,
    U,
    V,
    stripe,
    STRIDE: tl.constexpr,
    WRITE: tl.constexpr,
    TWO: tl.constexpr,
):
    j = tl.program_id(0)
    i = j
    if STRIDE > 0:
        # The gather is stripe-major. Store each rank's rows in token order.
        i = (j // STRIDE * 4 + stripe) * STRIDE + j % STRIDE
    offset = (j - i) * 3072
    o = i * 3072 + tl.arange(0, 1024)
    x, a = _piece(S, R0, M, W0, R1, Y, Z, W1, D, A, B, i, o, offset, WRITE, TWO)
    y, b = _piece(S, R0, M, W0, R1, Y, Z, W1, D, A, B, i, o + 1024, offset, WRITE, TWO)
    z, c = _piece(S, R0, M, W0, R1, Y, Z, W1, D, A, B, i, o + 2048, offset, WRITE, TWO)
    _emit(x, y, z, i, G, U)
    if TWO:
        _emit(a, b, c, i, H, V)


def read_ffn(
    streams: torch.Tensor, mixer: torch.Tensor, weights: list[torch.Tensor]
) -> torch.Tensor:
    retention, write, read, gain = weights
    x = torch.empty_like(mixer)
    rows = mixer.size(0)
    if rows:
        _wide_read[(rows,)](
            streams,
            retention,
            mixer,
            write,
            None,
            None,
            None,
            None,
            None,
            read,
            None,
            gain,
            None,
            x,
            None,
            0,
            0,
            False,
            False,
            num_warps=8,
            num_stages=1,
        )
    return x


def read_gdp(
    streams: torch.Tensor,
    mixer: torch.Tensor,
    routed: torch.Tensor,
    shared: torch.Tensor,
    weights: list[torch.Tensor],
    events: tuple[torch.cuda.Event, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Overlap residual writes, normalized reads and QKV/gate with the gather."""
    r0, w0, r1, w1, read, gain, projection = weights[:7]
    dual = len(weights) == 9
    rows = mixer.size(0)
    updated = torch.empty_like(streams)
    shortcut = mixer.new_empty((rows if dual else 0, 3072))
    padded = shared.size(0)
    normed = mixer.new_empty((padded, 3072))
    if padded != rows:
        assert len(events) == 4 and padded == 8192 and rows in _MIXED_ROWS
        normed[rows:].zero_()
    # With a shortcut the compiled pair reads it first, then the mixer.
    if dual:
        reads = (weights[7], read, weights[8], gain, shortcut, normed)
    else:
        reads = (read, None, gain, None, normed, None)
    if len(events) == 3:
        assert rows in _MIXED_ROWS
        qkv = mixer.new_empty((rows, 4608))
        c = _channel_start(rows)
        first = _PREFIX // 3072
        mid, end = (c + 3071) // 3072, (c + _PREFIX) // 3072
        # Straddling rows need the tail reduction too.
        for i, (lo, hi) in enumerate(
            ((0, first), (mid, end), (first, mid), (end, rows))
        ):
            if i < 3:
                events[i].wait()
            s = slice(lo, hi)
            _wide_read[(hi - lo,)](
                streams[s],
                r0,
                mixer[s],
                w0,
                r1,
                routed[s],
                shared[s],
                w1,
                updated[s],
                *reads[:4],
                reads[4][s],
                normed[s] if dual else None,
                0,
                0,
                True,
                dual,
                num_warps=8,
                num_stages=1,
            )
            torch.mm(normed[s], projection.t(), out=qkv[s])
        return updated, normed, shortcut, qkv
    qkv = None
    if events:
        assert len(events) == 4 and (rows in (8064, 8192) or padded != rows)
        qkv = mixer.new_empty((padded, 4608))
    parts = len(events) or 1
    count = padded // parts
    stride = count // 4 if events else 0
    for j in range(parts):
        if not count:
            break
        if events:
            events[j].wait()
        tile = shared.narrow(0, j * count, count)
        # Only the last stripe of the last owner can contain padding.
        valid = count if j + 1 < parts else rows - j * count
        _wide_read[(valid,)](
            streams,
            r0,
            mixer,
            w0,
            r1,
            routed,
            tile,
            w1,
            updated,
            *reads,
            j,
            stride,
            True,
            dual,
            num_warps=8,
            num_stages=1,
        )
        if qkv is not None:
            # One batched GEMM writes four disjoint slices without a repack.
            _project_stripe(normed, projection, qkv, j, stride)
    if padded != rows:
        assert qkv is not None
        return updated, normed[:rows], shortcut, qkv[:rows]
    return updated, normed, shortcut, qkv
