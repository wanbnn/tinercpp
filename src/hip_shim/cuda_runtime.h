/* hip_shim/cuda_runtime.h — traduz a API CUDA usada pelos kernels do tiner
 * para HIP (AMD ROCm). Compilando backend_cuda.cu / gpu_engine.cu com o clang
 * do HIP SDK (-x hip) e este diretório na frente do include path, os MESMOS
 * fontes viram o backend ROCm — uma única fonte de verdade para NVIDIA e AMD.
 * Mapeia só o que os fontes usam; acrescente entradas conforme necessário.
 */
#ifndef TINER_HIP_SHIM_CUDA_RUNTIME_H
#define TINER_HIP_SHIM_CUDA_RUNTIME_H

#include <hip/hip_runtime.h>

#define cudaError_t            hipError_t
#define cudaSuccess            hipSuccess
#define cudaGetErrorString     hipGetErrorString
#define cudaGetLastError       hipGetLastError
#define cudaGetDeviceCount     hipGetDeviceCount
#define cudaSetDevice          hipSetDevice
#define cudaDeviceSynchronize  hipDeviceSynchronize
#define cudaMalloc             hipMalloc
#define cudaFree               hipFree
#define cudaMemset             hipMemset
#define cudaMemcpy             hipMemcpy
#define cudaMemGetInfo         hipMemGetInfo
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost

#endif /* TINER_HIP_SHIM_CUDA_RUNTIME_H */
