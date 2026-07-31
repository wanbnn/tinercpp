cmake_minimum_required(VERSION 3.15)
project(tiner C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ----------------------------------------------------------------------------
# Backend de cálculo. Escolha em tempo de build:
#   -DTINER_BACKEND=cpu|cuda|rocm|vulkan|metal   (padrao: cpu)
#
#   vulkan  -> backend REAL (src/backend_vulkan.c + compute shader). Requer o
#              Vulkan SDK (find_package(Vulkan) e glslc/glslangValidator).
#   cuda/rocm/metal -> definem a macro e usam o GEMM de CPU como fallback; os
#              kernels reais estao em backends_gpu/ (pontos de extensao).
# ----------------------------------------------------------------------------
set(TINER_BACKEND "cpu" CACHE STRING "cpu|cuda|rocm|vulkan|metal")
option(TINER_OPENMP "Habilita OpenMP no backend de CPU" ON)

# O dispatcher (backend.c) e o kernel de CPU (backend_cpu.c) sao SEMPRE
# compilados: a CPU e o fallback automatico de qualquer backend de GPU.
set(TINER_BACKEND_SRC "")
set(TINER_GEN_HDR "")

if(TINER_BACKEND STREQUAL "vulkan")
  find_package(Vulkan REQUIRED)
  find_program(TINER_GLSLC NAMES glslc)
  find_program(TINER_GLSLANG NAMES glslangValidator)
  set(_spv    ${CMAKE_BINARY_DIR}/gemm.spv)
  set(_gendir ${CMAKE_BINARY_DIR}/generated)
  set(_hdr    ${_gendir}/gemm_spv.h)
  file(MAKE_DIRECTORY ${_gendir})
  if(TINER_GLSLC)
    add_custom_command(OUTPUT ${_spv}
      COMMAND ${TINER_GLSLC} -O ${CMAKE_SOURCE_DIR}/src/shaders/gemm.comp -o ${_spv}
      DEPENDS ${CMAKE_SOURCE_DIR}/src/shaders/gemm.comp
      COMMENT "glslc: gemm.comp -> SPIR-V")
  elseif(TINER_GLSLANG)
    add_custom_command(OUTPUT ${_spv}
      COMMAND ${TINER_GLSLANG} -V ${CMAKE_SOURCE_DIR}/src/shaders/gemm.comp -o ${_spv}
      DEPENDS ${CMAKE_SOURCE_DIR}/src/shaders/gemm.comp
      COMMENT "glslangValidator: gemm.comp -> SPIR-V")
  else()
    message(FATAL_ERROR "backend vulkan requer glslc ou glslangValidator (Vulkan SDK)")
  endif()
  add_custom_command(OUTPUT ${_hdr}
    COMMAND ${CMAKE_COMMAND} -DIN=${_spv} -DOUT=${_hdr} -P ${CMAKE_SOURCE_DIR}/cmake/embed_spv.cmake
    DEPENDS ${_spv} ${CMAKE_SOURCE_DIR}/cmake/embed_spv.cmake
    COMMENT "embute SPIR-V em gemm_spv.h")
  set(TINER_BACKEND_SRC src/backend_vulkan.c)
  set(TINER_GEN_HDR ${_hdr})
endif()

set(TINER_CUDA OFF)
if(TINER_BACKEND STREQUAL "cuda")
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(TINER_BACKEND_SRC src/backend_cuda.cu src/gpu_engine.cu)
    set(TINER_CUDA ON)
    message(STATUS "CUDA encontrado: ${CMAKE_CUDA_COMPILER}")
  else()
    message(WARNING "CUDA Toolkit (nvcc) nao encontrado; backend cuda usara fallback de CPU")
  endif()
endif()

# ROCm/HIP: reusa os MESMOS fontes do CUDA compilados como HIP (src/hip_shim/
# traduz cuda*->hip*, cublas*->hipblas*). Requer o AMD HIP SDK. No Windows,
# configure com o clang do SDK + Ninja:
#   cmake -S . -B build-rocm -G Ninja -DTINER_BACKEND=rocm ^
#     -DCMAKE_C_COMPILER="C:/Program Files/AMD/ROCm/6.4/bin/clang.exe" ^
#     -DCMAKE_CXX_COMPILER="C:/Program Files/AMD/ROCm/6.4/bin/clang++.exe"
set(TINER_HIP OFF)
if(TINER_BACKEND STREQUAL "rocm")
  enable_language(CXX)
  if(DEFINED ENV{HIP_PATH})
    file(TO_CMAKE_PATH "$ENV{HIP_PATH}" _hip_path)
    list(APPEND CMAKE_PREFIX_PATH "${_hip_path}")
  endif()
  find_package(hip CONFIG)
  find_package(hipblas CONFIG)
  find_package(hipblaslt CONFIG)
  if(hip_FOUND AND hipblas_FOUND)
    set(TINER_BACKEND_SRC src/backend_cuda.cu src/gpu_engine.cu)
    set_source_files_properties(src/backend_cuda.cu src/gpu_engine.cu
      PROPERTIES LANGUAGE CXX)   # compilados pelo clang com -x hip (abaixo)
    set(TINER_HIP ON)
    message(STATUS "HIP encontrado: ${hip_VERSION}")
  else()
    message(WARNING "HIP SDK nao encontrado; backend rocm usara fallback de CPU")
  endif()
endif()

add_library(tiner STATIC
  src/util.c
  src/backend.c
  src/backend_cpu.c
  ${TINER_BACKEND_SRC}
  ${TINER_GEN_HDR}
  src/tokenizer.c
  src/model.c
  src/optim.c
  src/rlhf.c
  src/sample.c
)
target_include_directories(tiner PUBLIC ${CMAKE_SOURCE_DIR}/include)

if(TINER_BACKEND STREQUAL "vulkan")
  target_include_directories(tiner PRIVATE ${CMAKE_BINARY_DIR}/generated)
  target_link_libraries(tiner PUBLIC Vulkan::Vulkan)
endif()

if(TINER_CUDA)
  target_compile_definitions(tiner PUBLIC TN_CUDA_KERNEL)
  set_target_properties(tiner PROPERTIES CUDA_ARCHITECTURES "75")  # RTX 20xx; ajuste se preciso
  find_package(CUDAToolkit)
  if(CUDAToolkit_FOUND)
    target_link_libraries(tiner PUBLIC CUDA::cudart CUDA::cublas)
  endif()
endif()

if(TINER_HIP)
  target_compile_definitions(tiner PUBLIC TN_HIP_KERNEL)
  # o shim entra ANTES dos headers do sistema p/ interceptar cuda_runtime.h etc.
  target_include_directories(tiner BEFORE PRIVATE ${CMAKE_SOURCE_DIR}/src/hip_shim)
  set(TINER_HIP_ARCH "gfx1200;gfx1201" CACHE STRING "arquiteturas AMD (RX 9060/9070 XT); ex.: gfx1100 p/ RX 7900")
  target_compile_options(tiner PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-xhip>)
  foreach(_arch ${TINER_HIP_ARCH})
    target_compile_options(tiner PRIVATE $<$<COMPILE_LANGUAGE:CXX>:--offload-arch=${_arch}>)
  endforeach()
  target_link_libraries(tiner PUBLIC hip::device roc::hipblas)
  if(hipblaslt_FOUND)
    target_link_libraries(tiner PUBLIC roc::hipblaslt)
    target_compile_definitions(tiner PRIVATE TN_HIPBLASLT)
    message(STATUS "hipBLASLt: habilitado")
  endif()
endif()

if(MSVC)
  # Release ja usa /O2; nao force para nao conflitar com /RTC1 do Debug
else()
  target_compile_options(tiner PRIVATE -O2 -ffast-math)
  if(NOT WIN32)   # clang do HIP SDK no Windows nao tem libm separada
    target_link_libraries(tiner PUBLIC m)
  endif()
endif()

string(TOUPPER ${TINER_BACKEND} _BK)
target_compile_definitions(tiner PUBLIC TN_BACKEND_${_BK})
message(STATUS "tiner backend: ${TINER_BACKEND}")

if(TINER_OPENMP)
  find_package(OpenMP)
  if(OpenMP_C_FOUND)
    target_compile_definitions(tiner PRIVATE TN_OPENMP)
    target_link_libraries(tiner PUBLIC OpenMP::OpenMP_C)
    message(STATUS "OpenMP: habilitado")
  else()
    message(STATUS "OpenMP: nao encontrado (seguindo sem)")
  endif()
endif()

add_executable(tiner-train tools/train_main.c)
add_executable(tiner-infer tools/infer_main.c)
add_executable(tiner-chat  tools/chat_main.c)
add_executable(tiner-tok   tools/tokenizer_main.c)
add_executable(tiner-rlhf  tools/rlhf_main.c)
add_executable(q8-demo     tools/q8_demo.c)
foreach(t tiner-train tiner-infer tiner-chat tiner-tok tiner-rlhf q8-demo)
  target_link_libraries(${t} PRIVATE tiner)
  if(TINER_HIP)   # link dirigido pelo clang++ (runtime C++ + registro de fatbin HIP)
    set_target_properties(${t} PROPERTIES LINKER_LANGUAGE CXX)
  endif()
endforeach()

if(TINER_CUDA OR TINER_HIP)   # validação do motor on-GPU (Stage B)
  add_executable(gpu-forward-check tools/gpu_forward_check.c)
  target_include_directories(gpu-forward-check PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(gpu-forward-check PRIVATE tiner)
  add_executable(gpu-backward-check tools/gpu_backward_check.c)
  target_include_directories(gpu-backward-check PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(gpu-backward-check PRIVATE tiner)
  if(TINER_HIP)
    set_target_properties(gpu-forward-check gpu-backward-check PROPERTIES LINKER_LANGUAGE CXX)
  endif()
endif()
