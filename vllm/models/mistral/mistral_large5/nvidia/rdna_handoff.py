# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Three-stream ML5 residual handoff to the next GDP block on gfx1100."""

import torch

from vllm.triton_utils import tl, triton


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
