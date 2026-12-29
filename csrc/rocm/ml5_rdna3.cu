// Torch ops over the gfx1100 kernels in ml5_rdna3_kernels.cu.
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <string_view>

#include "rocm/ml5_rdna3.h"
#include "rocm/ops.h"

namespace {

void check_gfx1100(const char* op) {
  const std::string_view arch =
      at::cuda::getCurrentDeviceProperties()->gcnArchName;
  TORCH_CHECK(arch.substr(0, arch.find(':')) == "gfx1100", op,
              " requires a gfx1100 GPU, got ", arch);
}

bool is_aligned(const at::Tensor& t, uintptr_t bytes) {
  return reinterpret_cast<uintptr_t>(t.const_data_ptr()) % bytes == 0;
}

}  // namespace

at::Tensor ml5_router_gemv_rdna3(const at::Tensor& x,
                                 const at::Tensor& packed) {
  using namespace ml5_rdna3;
  TORCH_CHECK(x.is_cuda() && packed.is_cuda() && x.device() == packed.device(),
              "ml5_router_gemv_rdna3: x and packed must be on the same GPU");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                  x.size(0) >= 1 && x.size(0) <= kMaxRows &&
                  x.size(1) == kHidden && x.is_contiguous() && is_aligned(x, 4),
              "ml5_router_gemv_rdna3: x must be contiguous, 4-byte aligned "
              "bfloat16 [1..16, 3072], got ",
              x.scalar_type(), " ", x.sizes());
  TORCH_CHECK(packed.scalar_type() == at::kInt &&
                  packed.sizes() == at::IntArrayRef({16, 384, 32, 4}) &&
                  packed.is_contiguous() && is_aligned(packed, 16),
              "ml5_router_gemv_rdna3: packed must be contiguous, 16-byte "
              "aligned int32 [16, 384, 32, 4], got ",
              packed.scalar_type(), " ", packed.sizes());

  const at::cuda::OptionalCUDAGuard device_guard(x.device());
  check_gfx1100("ml5_router_gemv_rdna3");
  auto out = at::empty({x.size(0), kExperts}, x.options().dtype(at::kFloat));
  C10_CUDA_CHECK(launch_router_gemv(
      x.const_data_ptr(), packed.const_data_ptr(), out.data_ptr<float>(),
      static_cast<int>(x.size(0)), at::cuda::getCurrentCUDAStream()));
  return out;
}

void ml5_sample_queue_rdna3(const at::Tensor& slot) {
  TORCH_CHECK(slot.is_cuda() && slot.scalar_type() == at::kLong &&
                  slot.numel() == 1 && slot.is_contiguous(),
              "ml5_sample_queue_rdna3: slot must be a contiguous one-element "
              "int64 GPU tensor, got ",
              slot.scalar_type(), " ", slot.sizes(), " on ", slot.device());

  const at::cuda::OptionalCUDAGuard device_guard(slot.device());
  check_gfx1100("ml5_sample_queue_rdna3");
  C10_CUDA_CHECK(ml5_rdna3::launch_sample_queue(
      slot.data_ptr<int64_t>(), at::cuda::getCurrentCUDAStream()));
}
