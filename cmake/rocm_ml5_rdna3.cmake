#
# Builds the gfx1100 ML5 kernels into the object library ${TARGET}. The inline
# assembly of the router is generated at build time.
#
function(ml5_rdna3_target TARGET)
  set(_SCRIPT ${CMAKE_SOURCE_DIR}/csrc/rocm/generate_ml5_router.py)
  set(_KERNELS ${CMAKE_SOURCE_DIR}/csrc/rocm/ml5_rdna3_kernels.cu)
  set(_OUT ${CMAKE_CURRENT_BINARY_DIR}/ml5_rdna3)
  set(_CHAIN ${_OUT}/ml5_router_chain.inc)
  # The input of the generated file, for tools/ci/rocm_kernel_symbol_map.py. This
  # also creates ${_OUT}.
  file(CONFIGURE OUTPUT ${_OUT}/generated-source-deps.json
    CONTENT "{\"${_CHAIN}\": [\"${_SCRIPT}\"]}\n" @ONLY)
  add_custom_command(
    OUTPUT ${_CHAIN}
    COMMAND ${Python_EXECUTABLE} ${_SCRIPT} ${_CHAIN}
    DEPENDS ${_SCRIPT}
    VERBATIM)

  add_library(${TARGET} OBJECT ${_KERNELS} ${_CHAIN})
  set_source_files_properties(${_KERNELS} PROPERTIES LANGUAGE ${VLLM_GPU_LANG})
  set_target_properties(${TARGET} PROPERTIES
    ${VLLM_GPU_LANG}_ARCHITECTURES gfx1100
    POSITION_INDEPENDENT_CODE ON)
  target_include_directories(${TARGET} PRIVATE ${_OUT})
  # -O3 regardless of build type. The router must round every FMA like the
  # reference chain, denormals included.
  target_compile_options(${TARGET} PRIVATE
    $<$<COMPILE_LANGUAGE:${VLLM_GPU_LANG}>:${VLLM_GPU_FLAGS}>
    -O3 -g0 -ffp-contract=off -fno-gpu-flush-denormals-to-zero
    -mno-wavefrontsize64)
endfunction()
