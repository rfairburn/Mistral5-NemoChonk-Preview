# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Three-stream ML5 residual handoff to the next GDP block on gfx1100."""

import os

import torch

from vllm.triton_utils import tl, triton

_MIXED_ROWS = (8067, 8070, 8073)
_PREFIX = 1 << 23  # Two full four-rank SIMPLE loops in BF16 elements.


def _channel_start(rows: int) -> int:
    # Round half the elements up to RCCL's 8 KiB all-reduce cell boundary.
    return ((rows * 1536 + 4095) // 4096) * 4096


class MixedReduction:
    """Validate the two-channel split once on the model's profile run."""

    def __init__(self) -> None:
        self.tested = False
        self.ready = None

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
            # Distinguish all four-input BF16 addition trees at every position.
            probes = (
                (238, 172, 103, -99),
                (-197, 117, 232, 222),
                (132, 245, -54, -229),
                (-228, 182, 203, 81),
            )
            x = torch.empty(
                (max(_MIXED_ROWS), 3072), device=comm.device, dtype=torch.bfloat16
            )
            full, split = torch.empty_like(x), torch.empty_like(x)
            for rows in _MIXED_ROWS:
                for values in probes:
                    src = x[:rows].fill_(values[comm.rank])
                    comm.all_reduce(src, full[:rows], stream=side)
                    self.reduce(comm, src, split[:rows])
                    bad.add_((full[:rows] != split[:rows]).any())
            if not comm.all_reduce(bad, stream=side).item():
                self.ready = (comm, comm.comm, side)

    def supports(self, comm, side: torch.cuda.Stream, src: torch.Tensor) -> bool:
        return (
            self.ready is not None
            and self.ready[0] is comm
            and self.ready[1] is comm.comm
            and self.ready[2] is side
            and not comm._stream_comms
            and src.size(0) in _MIXED_ROWS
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
    normed = torch.empty_like(mixer)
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
        assert len(events) == 4 and rows == 8064
        qkv = mixer.new_empty((rows, 4608))
    parts = len(events) or 1
    count = rows // parts
    stride = count // 4 if events else 0
    for j in range(parts):
        if not count:
            break
        if events:
            events[j].wait()
        tile = shared.narrow(0, j * count, count)
        _wide_read[(count,)](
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
            x = normed.view(4, 4, stride, 3072)[:, j]
            dst = qkv.view(4, 4, stride, 4608)[:, j]
            torch.bmm(x, projection.t().expand(4, -1, -1), out=dst)
    return updated, normed, shortcut, qkv
