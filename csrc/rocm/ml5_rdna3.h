// Launches of the gfx1100 kernels in ml5_rdna3_kernels.cu. Both are
// asynchronous on `stream` and return the launch error.
#pragma once

#include <hip/hip_runtime_api.h>

#include <cstdint>

namespace ml5_rdna3 {

constexpr int kMaxRows = 16;
constexpr int kExperts = 512;
constexpr int kHidden = 3072;

// out[m][n] = FP32 FMA chain over ascending k of x[m][k] * w[n][k], for
// 1 <= rows <= kMaxRows. x is BF16. packed holds the BF16 bits of w as
// [n / 32][k / 8][n % 32][k % 8].
hipError_t launch_router_gemv(const void* x, const void* packed, float* out,
                              int rows, hipStream_t stream);

// Writes the identity of the hardware queue behind `stream` to *slot.
hipError_t launch_sample_queue(int64_t* slot, hipStream_t stream);

}  // namespace ml5_rdna3
