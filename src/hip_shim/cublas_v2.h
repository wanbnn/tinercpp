/* hip_shim/cublas_v2.h — cuBLAS -> hipBLAS (rocBLAS por baixo).
 * HIPBLAS_V2 seleciona a API com hipDataType/hipblasComputeType_t (ROCm >= 6.1),
 * que casa 1:1 com a assinatura do cublasGemmEx que os fontes usam.
 * (ver hip_shim/cuda_runtime.h para a explicação do shim) */
#ifndef TINER_HIP_SHIM_CUBLAS_V2_H
#define TINER_HIP_SHIM_CUBLAS_V2_H

#ifndef HIPBLAS_V2
#define HIPBLAS_V2
#endif
#include <hipblas/hipblas.h>

#define cublasHandle_t     hipblasHandle_t
#define cublasCreate       hipblasCreate
#define cublasDestroy      hipblasDestroy
#define cublasSgemm        hipblasSgemm
#define cublasGemmEx       hipblasGemmEx

#define CUBLAS_OP_N        HIPBLAS_OP_N
#define CUBLAS_OP_T        HIPBLAS_OP_T
#define CUDA_R_16F         HIP_R_16F
#define CUDA_R_32F         HIP_R_32F
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP HIPBLAS_GEMM_DEFAULT

#endif /* TINER_HIP_SHIM_CUBLAS_V2_H */
