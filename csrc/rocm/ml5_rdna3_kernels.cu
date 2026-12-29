// gfx1100 kernels of ml5_rdna3.cu, written in HIP and built without hipify by
// cmake/rocm_ml5_rdna3.cmake.
#include <hip/hip_runtime.h>

#include "ml5_rdna3.h"

namespace ml5_rdna3 {

constexpr int kLanes = 32;
constexpr int kBlocks = kExperts / kLanes;

// Runs the chain of one lane over R rows: x and out are the row addresses, w is
// the address of the column block, vx, vw and vo are the byte offsets of the
// lane.
template <int R>
__device__ void chain(const uint64_t* x, uint64_t w, const uint64_t* out,
                      uint32_t vx, uint32_t vw, uint32_t vo);

#include "ml5_router_chain.inc"

// Group g computes column block g % kBlocks of row set g / kBlocks.
template <int R>
__global__ __attribute__((amdgpu_flat_work_group_size(kLanes, kLanes))) void
router_gemv(const void* x, const void* packed, float* out, int rows) {
  const int group = blockIdx.x, lane = threadIdx.x;
  const int first = group / kBlocks * R, block = group % kBlocks;
  uint64_t xs[R], outs[R];
#pragma clang loop unroll(full)
  for (int r = 0; r < R; ++r) {
    // A short last set repeats its first row: same value to the same address.
    const int row = first + r < rows ? first + r : first;
    xs[r] = reinterpret_cast<uint64_t>(static_cast<const uint16_t*>(x) +
                                       row * kHidden);
    outs[r] = reinterpret_cast<uint64_t>(out + row * kExperts + block * kLanes);
  }
  const uint64_t w = reinterpret_cast<uint64_t>(
      static_cast<const uint16_t*>(packed) + block * kLanes * kHidden);
  chain<R>(xs, w, outs, (lane & 15) * 4, lane * 16, lane * 4);
}

// The queue descriptor belongs to the runtime: never dereference it.
__global__ void sample_queue(int64_t* slot) {
#ifdef __HIP_DEVICE_COMPILE__
  *slot = reinterpret_cast<int64_t>(__builtin_amdgcn_queue_ptr());
#endif
}

hipError_t launch_router_gemv(const void* x, const void* packed, float* out,
                              int rows, hipStream_t stream) {
  static const void* const kernels[] = {
      reinterpret_cast<const void*>(&router_gemv<1>),
      reinterpret_cast<const void*>(&router_gemv<2>),
      reinterpret_cast<const void*>(&router_gemv<3>),
      reinterpret_cast<const void*>(&router_gemv<4>)};
  // Fewest waves with at most four rows each.
  const int sets = (rows + 3) / 4, rows_per_set = (rows + sets - 1) / sets;
  void* args[] = {&x, &packed, &out, &rows};
  return hipLaunchKernel(kernels[rows_per_set - 1], dim3(sets * kBlocks),
                         dim3(kLanes), args, 0, stream);
}

hipError_t launch_sample_queue(int64_t* slot, hipStream_t stream) {
  void* args[] = {&slot};
  return hipLaunchKernel(reinterpret_cast<const void*>(&sample_queue), dim3(1),
                         dim3(1), args, 0, stream);
}

}  // namespace ml5_rdna3
