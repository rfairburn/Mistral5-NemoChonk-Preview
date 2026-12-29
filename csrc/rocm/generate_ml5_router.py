#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generate the inline assembly of the gfx1100 ML5 router GEMV.

Usage: `generate_ml5_router.py OUTPUT`

One lane owns one output column and runs `acc[r] = fma(x[r][k], w[k], acc[r])` for
ascending `k` over R rows, which hides the FMA latency. `x` sits in VGPRs, 16
consecutive `k` per register, and DPP `row_share` broadcasts it. Weights go through a
register ring that covers 128 `k` and is refilled as it is consumed.

Every vmcnt is derived from the in-order load sequence. The prologue issues its loads
in the order the loop refills them, so the counts hold for every pass.
"""

import sys
from pathlib import Path

K = 3072
MAX_ROWS = 4
RING_K = 128  # k per pass over the ring
RING_LOADS = 16  # 16-byte weight loads per pass, 8 k each
LOAD_STRIDE = 512  # bytes between the loads of one lane
CHUNKS = 4  # x loads per row and pass, 32 k each

# VGPRs of the ring; x and the decoded values follow it.
RING = 16
RAW = RING + 4 * RING_LOADS
# SGPRs: weight and per-row x pointers (pairs), pass count, BF16 mask, temporaries.
W, X, COUNT, MASK, W_BACK, X_BACK = 40, 42, 50, 51, 52, 53


def chain(rows: int) -> tuple[list[str], int]:
    """Return the instructions for `rows` rows and the end of the VGPRs they use."""
    lo = RAW + CHUNKS * rows  # FP32 x of the current chunk, even and odd k
    hi = lo + rows
    even = hi + rows  # decoded even-k weights of two consecutive pairs
    out: list[str] = []
    emit = out.append
    issued = completed = 0
    load_index: dict[int, int] = {}  # register -> load that writes it

    def load(reg: int, text: str, count: int = 1):
        nonlocal issued
        emit(text)
        load_index.update(dict.fromkeys(range(reg, reg + count), issued))
        issued += 1

    def wait(reg: int):
        nonlocal completed
        if load_index[reg] >= completed:
            completed = load_index[reg] + 1
            emit(f"s_waitcnt vmcnt({issued - completed})")

    def load_x(chunk: int):
        for r in range(rows):
            reg, ptr = RAW + chunk * rows + r, X + 2 * r
            load(
                reg,
                f"global_load_b32 v{reg}, %[vx], s[{ptr}:{ptr + 1}] "
                f"offset:{chunk * 64}",
            )

    def load_w(i: int):
        reg = RING + 4 * i
        load(
            reg,
            f"global_load_b128 v[{reg}:{reg + 3}], %[vw], s[{W}:{W + 1}] "
            f"offset:{i % 8 * LOAD_STRIDE}",
            count=4,
        )
        if i % 8 == 7:  # keep the offsets within their 13 signed bits
            advance(W, 8 * LOAD_STRIDE)

    def advance(ptr: int, size: int):
        emit(f"s_add_u32 s{ptr}, s{ptr}, {size:#x}")
        emit(f"s_addc_u32 s{ptr + 1}, s{ptr + 1}, 0")

    def rewind(ptr: int, size_reg: int):
        emit(f"s_sub_u32 s{ptr}, s{ptr}, s{size_reg}")
        emit(f"s_subb_u32 s{ptr + 1}, s{ptr + 1}, 0")

    def decode_x(chunk: int):
        raw = RAW + chunk * rows
        wait(raw + rows - 1)
        for r in range(rows):
            emit(f"v_lshlrev_b32_e32 v{lo + r}, 16, v{raw + r}")
        for r in range(rows):
            emit(f"v_and_b32_e32 v{hi + r}, s{MASK}, v{raw + r}")

    def decode_w(pair: int):
        reg = RING + pair
        wait(reg)
        emit(f"v_lshlrev_b32_e32 v{even + pair % 2}, 16, v{reg}")
        emit(f"v_and_b32_e32 v{reg}, s{MASK}, v{reg}")

    def fma(x: int, lane: int, w: int):
        for r in range(rows):
            emit(
                f"v_fmac_f32_dpp %[a{r}], v{x + r}, v{w} "
                f"row_share:{lane} row_mask:0xf bank_mask:0xf"
            )

    emit(f"s_mov_b64 s[{W}:{W + 1}], %[w]")
    for r in range(rows):
        emit(f"s_mov_b64 s[{X + 2 * r}:{X + 2 * r + 1}], %[x{r}]")
    emit(f"s_mov_b32 s{COUNT}, {K // RING_K}")
    emit(f"s_mov_b32 s{MASK}, 0xffff0000")
    for chunk in range(CHUNKS):
        load_x(chunk)
        for i in range(4):
            load_w(4 * chunk + i)
    for r in range(rows):
        advance(X + 2 * r, 2 * RING_K)
    per_pass = issued

    emit(".Lchain%=:")
    # The last pass reloads the lines it is consuming instead of running past the
    # weight. A separate last body would cost more on a cold I-cache.
    emit(f"s_cmp_eq_u32 s{COUNT}, 1")
    emit(f"s_cselect_b32 s{W_BACK}, {RING_LOADS * LOAD_STRIDE:#x}, 0")
    emit(f"s_cselect_b32 s{X_BACK}, {2 * RING_K:#x}, 0")
    rewind(W, W_BACK)
    for r in range(rows):
        rewind(X + 2 * r, X_BACK)
    decode_w(0)
    for chunk in range(CHUNKS):
        decode_x(chunk)
        load_x(chunk)
        for lane in range(16):  # k = 2 * pair and 2 * pair + 1
            pair = 16 * chunk + lane
            fma(lo, lane, even + pair % 2)
            # Decode the next pair here, so that its latency is hidden.
            if pair + 1 < RING_K // 2:
                decode_w(pair + 1)
            fma(hi, lane, RING + pair)
            if pair % 4 == 3:
                load_w(pair // 4)
    for r in range(rows):
        advance(X + 2 * r, 2 * RING_K)
    # Steady state: every pass issues as many loads as the prologue.
    assert issued == 2 * per_pass and per_pass <= 63
    emit(f"s_sub_u32 s{COUNT}, s{COUNT}, 1")
    emit(f"s_cmp_lg_u32 s{COUNT}, 0")
    emit("s_cbranch_scc1 .Lchain%=")
    for r in range(rows):
        emit(f"global_store_b32 %[vo], %[a{r}], %[o{r}]")
    # The compiler cannot see the loads still in flight.
    emit("s_waitcnt vmcnt(0)")
    return out, even + 2


def specialization(rows: int) -> str:
    code, vgpr_end = chain(rows)
    accumulators = ", ".join(f"a{r} = 0.0f" for r in range(rows))
    body = "\n".join(f'      "{line}\\n"' for line in code)
    outputs = ", ".join(f'[a{r}] "+&v"(a{r})' for r in range(rows))
    pointers = ", ".join(
        f'[x{r}] "s"(x[{r}]), [o{r}] "s"(out[{r}])' for r in range(rows)
    )
    registers = [f"v{i}" for i in range(RING, vgpr_end)]
    registers += [f"s{i}" for i in range(W, X_BACK + 1)]
    clobbers = ", ".join(f'"{name}"' for name in ["memory", "scc", *registers])
    return f"""
template <>
__device__ __forceinline__ void chain<{rows}>(
    const uint64_t* x, uint64_t w, const uint64_t* out, uint32_t vx, uint32_t vw,
    uint32_t vo) {{
  float {accumulators};
  __asm__ volatile(
{body}
      : {outputs}
      : [w] "s"(w), [vx] "v"(vx), [vw] "v"(vw), [vo] "v"(vo), {pointers}
      : {clobbers});
}}
"""


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(
        "// Generated by csrc/rocm/generate_ml5_router.py, do not edit.\n"
        + "".join(specialization(rows) for rows in range(1, MAX_ROWS + 1))
    )
