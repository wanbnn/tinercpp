/* gpu_engine.cu — motor on-GPU (Stage B). Mantém as ativações RESIDENTES no
 * device ao longo de todo o forward: a única transferência é tokens (entrada)
 * e logits (saída). Elimina o H2D/D2H por GEMM.
 *
 * Espelha exatamente o forward de model.c (RMSNorm, RoPE, GQA, flash-attention,
 * SwiGLU, pesos atados) e é validado contra ele (tools/gpu_forward_check.c).
 */
#include "tiner/config.h"
#include "backend_internal.h"   /* tn_cu_init e as declarações das funções tn_cu_* */
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#ifdef TN_HIPBLASLT
#include <hipblaslt/hipblaslt.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>

#define ENG_EPS 1e-5f
#define TILE 16
#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
    fprintf(stderr,"gpu_engine: %s @ %d\n",cudaGetErrorString(e),__LINE__); return 0; } } while(0)

/* ---------------- kernels ---------------- */
/* Redução de bloco por wave shuffle. Para hd=128 na RDNA4 são duas waves de
 * 64; substitui 7 barreiras por redução por apenas 2. */
__device__ static inline float e_block_sum(float v, float *sh, int active) {
    int lane=threadIdx.x%warpSize, wave=threadIdx.x/warpSize;
    for(int o=warpSize/2;o>0;o>>=1) {
#ifdef TN_HIP_KERNEL
        v += __shfl_down(v,o,warpSize);
#else
        v += __shfl_down_sync(0xffffffffu,v,o);
#endif
    }
    if(lane==0) sh[wave]=v;
    __syncthreads();
    int nw=(active+warpSize-1)/warpSize;
    if(threadIdx.x==0) {
        float s=0; for(int i=0;i<nw;++i) s+=sh[i]; sh[0]=s;
    }
    __syncthreads();
    return sh[0];
}

__global__ void e_embed(const int *tok, const float *emb, float *x, int T, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= T * C) return;
    x[i] = emb[(size_t)tok[i / C] * C + (i % C)];
}
__global__ void e_rmsnorm(const float *x, const float *g, float *out, float *rstd, int T, int C) {
    int t = blockIdx.x; if (t >= T) return;
    const float *xr = x + (size_t)t * C; float *or_ = out + (size_t)t * C;
    __shared__ float sh[256];
    float s = 0; for (int c = threadIdx.x; c < C; c += blockDim.x) s += xr[c] * xr[c];
    sh[threadIdx.x] = s; __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) { if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o]; __syncthreads(); }
    float rs = rsqrtf(sh[0] / C + ENG_EPS);
    if (threadIdx.x == 0 && rstd) rstd[t] = rs;
    for (int c = threadIdx.x; c < C; c += blockDim.x) or_[c] = xr[c] * rs * g[c];
}
__global__ void e_rope(float *qkv, int R, int T, int C, int nq, int nkv, int pos0, int inv) {
    int r = blockIdx.x; if (r >= R) return;
    int hd = C / nq, kvdim = nkv * hd, W = C + 2 * kvdim, p = pos0 + (r % T);
    float *row = qkv + (size_t)r * W;
    int nQ = nq * (hd / 2), nK = nkv * (hd / 2);
    for (int idx = threadIdx.x; idx < nQ + nK; idx += blockDim.x) {
        float *base; int j;
        if (idx < nQ) { base = row + (idx / (hd / 2)) * hd; j = idx % (hd / 2); }
        else { int k = idx - nQ; base = row + C + (k / (hd / 2)) * hd; j = k % (hd / 2); }
        float th = powf(10000.0f, -2.0f * j / hd), ang = p * th; if (inv) ang = -ang;
        float cs = cosf(ang), sn = sinf(ang);
        float a = base[2 * j], b = base[2 * j + 1];
        base[2 * j] = a * cs - b * sn; base[2 * j + 1] = a * sn + b * cs;
    }
}
/* flash-attention forward: 1 BLOCO por (cabeça,query), 1 thread por dimensão hd.
 * Lança com blockDim = hd. Produto interno via redução em shared; acumulador da
 * saída em registrador (sem o array local que vazava). Softmax online. */
__global__ void e_flash(const float *qkv, float *lse, float *attn, int B, int T, int C, int nq, int nkv) {
    int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    int b = r / T, t = r - b * T, R = B * T, r0 = b * T;
    int hd = C / nq, kvdim = nkv * hd, W = C + 2 * kvdim, G = nq / nkv, hk = h / G;
    float scale = rsqrtf((float)hd);
    float qd = qkv[(size_t)r * W + h * hd + d];
    __shared__ float red[256];
    float m = -1e30f, l = 0.0f, acc = 0.0f;
    for (int s = 0; s <= t; ++s) {
        int rs = r0 + s;
        float sc=e_block_sum(qd*qkv[(size_t)rs*W+C+hk*hd+d],red,hd)*scale;
        float mnew = fmaxf(m, sc), corr = expf(m - mnew), p = expf(sc - mnew);
        l = l * corr + p;
        acc = acc * corr + p * qkv[(size_t)rs * W + C + kvdim + hk * hd + d];
        m = mnew;
    }
    attn[(size_t)r * C + h * hd + d] = acc / l;
    if (d == 0 && lse) lse[(size_t)h * R + r] = m + logf(l);
}
__global__ void e_swiglu(const float *gate, const float *up, float *h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    float gt = gate[i], s = 1.0f / (1.0f + expf(-gt));
    h[i] = (gt * s) * up[i];
}
__global__ void e_add(float *a, const float *b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] += b[i];
}
/* C[M,N] = A[M,K]*op(B) (+bias). transB=1: B é [N,K]. */
__global__ void e_gemm(int M, int N, int K, const float *A, const float *B,
                       const float *bias, float *C, int transB) {
    __shared__ float As[TILE][TILE], Bs[TILE][TILE];
    int ty = threadIdx.y, tx = threadIdx.x;
    int row = blockIdx.y * TILE + ty, col = blockIdx.x * TILE + tx;
    float acc = 0;
    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int kA = t * TILE + tx, kB = t * TILE + ty;
        As[ty][tx] = (row < M && kA < K) ? A[(size_t)row * K + kA] : 0.0f;
        Bs[ty][tx] = (col < N && kB < K) ? (transB ? B[(size_t)col * K + kB] : B[(size_t)kB * N + col]) : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < M && col < N) { if (bias) acc += bias[col]; C[(size_t)row * N + col] = acc; }
}

/* soma bias por coluna: C[m,n] += bias[n] */
__global__ void e_addbias(float *C, const float *bias, int M, int N) {
    int i = blockIdx.x*blockDim.x+threadIdx.x; if (i >= M*N) return; C[i] += bias[i % N];
}

/* cuBLAS (column-major). Nossos buffers são row-major; usamos a identidade
 * C_row = A_row·B_row  <=>  C^T_col = B^T_col·A^T_col, trocando os operandos. */
static cublasHandle_t g_cublas = NULL;
static void ensure_cublas(void) { if (!g_cublas) cublasCreate(&g_cublas); }

#ifdef TN_HIPBLASLT
/* Planos hipBLASLt persistentes por shape. O treino repete poucas dezenas de
 * shapes milhares de vezes; descritores e heurística são pagos uma vez. */
typedef struct {
    int used, m,n,k,ta,tb,out_half;
    hipblasLtMatmulDesc_t op;
    hipblasLtMatrixLayout_t ad,bd,cd;
    hipblasLtMatmulAlgo_t algo;
} LtPlan;
static hipblasLtHandle_t g_lt=NULL;
static LtPlan g_ltp[64]; static int g_ltpn=0;
static void *g_ltwork=NULL; static size_t g_ltwork_n=32u*1024u*1024u;
static long g_lt_calls=0, g_lt_fallbacks=0;

static LtPlan *lt_plan(int m,int n,int k,int ta,int tb,int out_half) {
    for(int i=0;i<g_ltpn;++i) {
        LtPlan *p=&g_ltp[i];
        if(p->m==m&&p->n==n&&p->k==k&&p->ta==ta&&p->tb==tb&&p->out_half==out_half) return p;
    }
    if(g_ltpn>=64) return NULL;
    if(!g_lt) {
        if(hipblasLtCreate(&g_lt)!=HIPBLAS_STATUS_SUCCESS) return NULL;
        if(cudaMalloc(&g_ltwork,g_ltwork_n)!=cudaSuccess) { g_ltwork=NULL; g_ltwork_n=0; }
    }
    LtPlan *p=&g_ltp[g_ltpn]; memset(p,0,sizeof(*p));
    p->m=m;p->n=n;p->k=k;p->ta=ta;p->tb=tb;p->out_half=out_half;
    hipblasOperation_t opa=ta?HIPBLAS_OP_T:HIPBLAS_OP_N, opb=tb?HIPBLAS_OP_T:HIPBLAS_OP_N;
    hipDataType ot=out_half?HIP_R_16F:HIP_R_32F;
    if(hipblasLtMatmulDescCreate(&p->op,HIPBLAS_COMPUTE_32F,HIP_R_32F)!=HIPBLAS_STATUS_SUCCESS) return NULL;
    if(hipblasLtMatmulDescSetAttribute(p->op,HIPBLASLT_MATMUL_DESC_TRANSA,&opa,sizeof(opa))!=HIPBLAS_STATUS_SUCCESS) return NULL;
    if(hipblasLtMatmulDescSetAttribute(p->op,HIPBLASLT_MATMUL_DESC_TRANSB,&opb,sizeof(opb))!=HIPBLAS_STATUS_SUCCESS) return NULL;
    uint64_t ar=ta?k:m, ac=ta?m:k, br=tb?n:k, bc=tb?k:n;
    int64_t ald=(int64_t)ar, bld=(int64_t)br;
    if(hipblasLtMatrixLayoutCreate(&p->ad,HIP_R_16F,ar,ac,ald)!=HIPBLAS_STATUS_SUCCESS) return NULL;
    if(hipblasLtMatrixLayoutCreate(&p->bd,HIP_R_16F,br,bc,bld)!=HIPBLAS_STATUS_SUCCESS) return NULL;
    if(hipblasLtMatrixLayoutCreate(&p->cd,ot,m,n,m)!=HIPBLAS_STATUS_SUCCESS) return NULL;
    hipblasLtMatmulPreference_t pref=NULL;
    if(hipblasLtMatmulPreferenceCreate(&pref)!=HIPBLAS_STATUS_SUCCESS) return NULL;
    uint64_t ws=(uint64_t)g_ltwork_n;
    hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&ws,sizeof(ws));
    hipblasLtMatmulHeuristicResult_t hr[8]; int got=0;
    hipblasStatus_t st=hipblasLtMatmulAlgoGetHeuristic(g_lt,p->op,p->ad,p->bd,p->cd,p->cd,pref,8,hr,&got);
    hipblasLtMatmulPreferenceDestroy(pref);
    if(st!=HIPBLAS_STATUS_SUCCESS||got<1) return NULL;
    p->algo=hr[0].algo; p->used=1; g_ltpn++; return p;
}

static int lt_gemm(int m,int n,int k,int ta,int tb,const __half *A,const __half *B,
                   void *C,int out_half,float beta) {
    g_lt_calls++;
    LtPlan *p=lt_plan(m,n,k,ta,tb,out_half);
    if(!p||!p->used) { g_lt_fallbacks++; return 0; }
    const float alpha=1.0f;
    hipblasStatus_t st=hipblasLtMatmul(g_lt,p->op,&alpha,A,p->ad,B,p->bd,&beta,
                                       C,p->cd,C,p->cd,&p->algo,
                                       g_ltwork,g_ltwork_n,(hipStream_t)0);
    if(st!=HIPBLAS_STATUS_SUCCESS) g_lt_fallbacks++;
    return st==HIPBLAS_STATUS_SUCCESS;
}
#endif

/* mixed precision opt-in (TINER_FP16=1): GEMM com entrada fp16 + acumulação fp32
 * nos tensor cores da Turing. Acurácia ~ fp32 (acumula em fp32); a loss acompanha. */
static int g_fp16 = -1;
static void ensure_fp16(void) { if (g_fp16<0) g_fp16 = getenv("TINER_FP16") ? 1 : 0; }
extern "C" void tn_cu_set_fp16(int on) { g_fp16 = on ? 1 : 0; }   /* override explícito do CLI */

/* fp16w: pesos das matrizes GRANDES em fp16 e gradientes em fp32 no device
 * (~8 B/param com Adam8). O grad FP32 mantém a faixa dinâmica e permite que
 * hipBLASLt use uma saída eficiente; pesos usam arredondamento estocástico. */
static int   g_fp16w  = 0;
static float g_lscale = 1.0f;    /* loss scale corrente (dinâmico p/ baixo) */
static int   g_microbatch = 0;   /* 0=automático; efetivo definido no begin */
extern "C" void tn_cu_set_fp16w(int on) { g_fp16w = on ? 1 : 0; }
extern "C" void tn_cu_set_microbatch(int n) { g_microbatch = n > 0 ? n : 0; }

/* registro dos buffers de device que são fp16 (base pointers de dW/dG grandes).
 * gemm()/gemm_atb() consultam para pular a conversão (peso) ou acumular em
 * fp16 (grad). Linear scan: ~300 entradas, custo nulo perto de um GEMM. */
static const void *g_h16[4096]; static int g_h16n = 0;
static void h16_clear(void) { g_h16n = 0; }
static void h16_add(const void *p) { if (g_h16n < 4096) g_h16[g_h16n++] = p; }
static int  is_h16(const void *p) {
    for (int i = 0; i < g_h16n; ++i) if (g_h16[i] == p) return 1;
    return 0;
}

static __half *g_ha=NULL, *g_hb=NULL; static size_t g_hcap=0;
static void ensure_half(size_t need) {
    if (need > g_hcap) { cudaFree(g_ha); cudaFree(g_hb);
        cudaMalloc((void**)&g_ha, need*sizeof(__half)); cudaMalloc((void**)&g_hb, need*sizeof(__half)); g_hcap=need; }
}
__global__ void e_f32_to_f16(const float *x, __half *y, size_t n) {
    size_t i = (size_t)blockIdx.x*blockDim.x+threadIdx.x; if (i<n) y[i] = __float2half(x[i]);
}
__global__ void e_f16_to_f32(const __half *x, float *y, size_t n) {
    size_t i = (size_t)blockIdx.x*blockDim.x+threadIdx.x; if (i<n) y[i] = __half2float(x[i]);
}
#define GEX_AB(opA,opB,Bp,ldb,Ap,lda,beta) \
    cublasGemmEx(g_cublas, opA, opB, N, M, K, &al, Bp, CUDA_R_16F, ldb, Ap, CUDA_R_16F, lda, \
                 &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)

/* C[M,N] = A[M,K]·op(B) (+bias). transB=1: B é [N,K] (usa B^T).
 * B pode ser um peso residente em fp16 (fp16w): usa direto, sem conversão. */
static void gemm(int M, int N, int K, const float *A, const float *B, const float *bias, float *C, int transB) {
    ensure_cublas(); ensure_fp16();
    const float al=1.0f, be=0.0f;
    int Bh = g_fp16w && is_h16(B);
    if (g_fp16 || Bh) {
        size_t na=(size_t)M*K, nb=(size_t)K*N; ensure_half(na>nb?na:nb);
        e_f32_to_f16<<<(na+255)/256,256>>>(A, g_ha, na);
        const __half *Bp = (const __half*)B;
        if (!Bh) { e_f32_to_f16<<<(nb+255)/256,256>>>(B, g_hb, nb); Bp = g_hb; }
        int lt_ok=0;
#ifdef TN_HIPBLASLT
        lt_ok=lt_gemm(N,M,K,transB,0,Bp,g_ha,C,0,be);
#endif
        if (!lt_ok) {
            if (transB) GEX_AB(CUBLAS_OP_T, CUBLAS_OP_N, Bp, K, g_ha, K, be);
            else        GEX_AB(CUBLAS_OP_N, CUBLAS_OP_N, Bp, N, g_ha, K, be);
        }
    } else if (transB)
        cublasSgemm(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &al, B, K, A, K, &be, C, N);
    else
        cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &al, B, N, A, K, &be, C, N);
    if (bias) e_addbias<<<((size_t)M*N+255)/256,256>>>(C, bias, M, N);
}

/* ---------------- kernels backward ---------------- */
__global__ void e_copy(float *d, const float *s, int n) { int i = blockIdx.x*blockDim.x+threadIdx.x; if (i<n) d[i]=s[i]; }
__global__ void e_zero(float *d, int n) { int i = blockIdx.x*blockDim.x+threadIdx.x; if (i<n) d[i]=0.0f; }

/* C[M,N] += A^T @ B (A é [K,M], B é [K,N]) — gradiente de pesos */
__global__ void e_gemm_atb(int M, int N, int K, const float *A, const float *B, float *C) {
    int m = blockIdx.y*blockDim.y+threadIdx.y, n = blockIdx.x*blockDim.x+threadIdx.x;
    if (m>=M||n>=N) return;
    float acc=0; for (int k=0;k<K;++k) acc += A[(size_t)k*M+m]*B[(size_t)k*N+n];
    C[(size_t)m*N+n] += acc;
}
/* db[N] += sum_t B[t,N] */
__global__ void e_colsum(const float *B, float *db, int T, int N) {
    int n = blockIdx.x*blockDim.x+threadIdx.x; if (n>=N) return;
    float s=0; for (int t=0;t<T;++t) s += B[(size_t)t*N+n]; db[n]+=s;
}
/* RMSNorm backward (xn=x*rstd). dg via atomicAdd; dx acc ou set. */
__global__ void e_rmsnorm_bwd(const float *dout, const float *x, const float *g,
                              const float *rstd, float *dg, float *dx, int acc, int T, int C) {
    int t = blockIdx.x; if (t>=T) return;
    const float *dor=dout+(size_t)t*C; const float *xr=x+(size_t)t*C; float *dxr=dx+(size_t)t*C;
    float rs=rstd[t]; __shared__ float sh[256];
    float D=0; for (int c=threadIdx.x;c<C;c+=blockDim.x){ float xn=xr[c]*rs; D += (dor[c]*g[c])*xn; }
    sh[threadIdx.x]=D; __syncthreads();
    for (int o=blockDim.x/2;o>0;o>>=1){ if(threadIdx.x<o) sh[threadIdx.x]+=sh[threadIdx.x+o]; __syncthreads(); }
    D=sh[0]; float coef=rs/C*D;
    for (int c=threadIdx.x;c<C;c+=blockDim.x){
        float xn=xr[c]*rs, dxn=dor[c]*g[c], v=rs*dxn - coef*xn;
        if (acc) dxr[c]+=v; else dxr[c]=v;
        atomicAdd(&dg[c], dor[c]*xn);
    }
}
/* SwiGLU backward: d_h -> d_gate, d_up */
__global__ void e_swiglu_bwd(const float *gate, const float *up, const float *dh,
                             float *dgate, float *dup, int n) {
    int i = blockIdx.x*blockDim.x+threadIdx.x; if (i>=n) return;
    float gt=gate[i], s=1.0f/(1.0f+expf(-gt)), sw=gt*s, dsw=s*(1.0f+gt*(1.0f-s)), d=dh[i];
    dgate[i]=(d*up[i])*dsw; dup[i]=d*sw;
}
/* D[h,t] = dot(dO[h,t], O[h,t]), reutilizado por dQ e dK/dV. */
__global__ void e_attn_dot(const float *out, const float *d_attn, float *D,
                           int R, int C, int nq) {
    int h=blockIdx.x, r=blockIdx.y, d=threadIdx.x, hd=C/nq;
    __shared__ float red[256];
    red[d]=d_attn[(size_t)r*C+h*hd+d]*out[(size_t)r*C+h*hd+d]; __syncthreads();
    for(int o=hd/2;o>0;o>>=1){ if(d<o) red[d]+=red[d+o]; __syncthreads(); }
    if(d==0) D[(size_t)h*R+r]=red[0];
}

/* dQ: um escritor por (head,query,dim), sem atomics. */
__global__ void e_flash_bwd_q(const float *qkv, const float *lse, const float *out,
                              const float *d_attn, const float *D, float *P, float *DS,
                              float *d_qkv,
                              int B, int T, int C, int nq, int nkv) {
    int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    int b = r / T, t = r - b * T, R = B * T, r0 = b * T;
    int hd = C / nq, kvdim = nkv * hd, W = C + 2 * kvdim, G = nq / nkv, hk = h / G;
    float scale = rsqrtf((float)hd);
    float dod = d_attn[(size_t)r * C + h * hd + d];
    float qd  = qkv[(size_t)r * W + h * hd + d];
    __shared__ float red[256];
    float Dt = D[(size_t)h*R+r];
    float L = lse[(size_t)h * R + r];
    float dq = 0.0f;
    for (int s = 0; s <= t; ++s) {
        int rs = r0 + s;
        float kd = qkv[(size_t)rs*W + C + hk*hd + d];
        float vd = qkv[(size_t)rs*W + C + kvdim + hk*hd + d];
        red[d]=qd*kd; __syncthreads();
        for(int o=hd/2;o>0;o>>=1){ if(d<o) red[d]+=red[d+o]; __syncthreads(); }
        float p=expf(red[0]*scale-L); __syncthreads();
        red[d]=dod*vd; __syncthreads();
        for(int o=hd/2;o>0;o>>=1){ if(d<o) red[d]+=red[d+o]; __syncthreads(); }
        float dp=red[0]; __syncthreads();
        float ds = p*(dp - Dt)*scale;
        if(d==0) {
            size_t z=((size_t)h*R+r)*T+s;
            P[z]=p; DS[z]=ds;
        }
        dq += ds*kd;
    }
    d_qkv[(size_t)r*W + h*hd + d] = dq;   /* dq: único para este (h,t) */
}

/* dK/dV: um bloco por (cabeça KV, posição de chave). Cada thread acumula uma
 * dimensão através de todas as queries causais que usam essa chave. Escritor
 * único elimina os bilhões de atomicAdd do kernel anterior. */
__global__ void e_flash_bwd_kv(const float *qkv, const float *d_attn,
                               const float *P, const float *DS, float *d_qkv,
                               int B, int T, int C, int nq, int nkv) {
    int hk=blockIdx.x, rkey=blockIdx.y, d=threadIdx.x;
    int b=rkey/T, s=rkey-b*T, R=B*T, r0=b*T;
    int hd=C/nq, kvdim=nkv*hd, W=C+2*kvdim, G=nq/nkv;
    float dk=0.0f, dv=0.0f;
    for(int h=hk*G;h<(hk+1)*G;++h) {
        for(int t=s;t<T;++t) {
            int r=r0+t;
            float qd=qkv[(size_t)r*W+h*hd+d];
            float dod=d_attn[(size_t)r*C+h*hd+d];
            size_t z=((size_t)h*R+r)*T+s;
            float p=P[z], ds=DS[z];
            dk += ds*qd;
            dv += p*dod;
        }
    }
    d_qkv[(size_t)rkey*W+C+hk*hd+d]=dk;
    d_qkv[(size_t)rkey*W+C+kvdim+hk*hd+d]=dv;
}
/* embedding backward: scatter-add do grad do fluxo em tok_emb.g */
__global__ void e_embed_bwd(const int *tok, const float *dx, float *demb, int T, int C) {
    int i = blockIdx.x*blockDim.x+threadIdx.x; if (i>=T*C) return;
    atomicAdd(&demb[(size_t)tok[i/C]*C + (i%C)], dx[i]);
}
/* cross-entropy: dlogits=(softmax-onehot)*invN por linha; loss[t] por linha */
__global__ void e_cross_entropy(const float *logits, const int *targets, float *dl,
                                float *loss, int T, int V, float invN) {
    int t = blockIdx.x; if (t>=T) return;
    const float *lr=logits+(size_t)t*V; float *dr=dl+(size_t)t*V; int tgt=targets[t];
    __shared__ float sh[256];
    if (tgt<0){ for(int v=threadIdx.x;v<V;v+=blockDim.x) dr[v]=0; if(threadIdx.x==0) loss[t]=0; return; }
    float mx=-1e30f; for(int v=threadIdx.x;v<V;v+=blockDim.x) mx=fmaxf(mx,lr[v]);
    sh[threadIdx.x]=mx; __syncthreads();
    for(int o=blockDim.x/2;o>0;o>>=1){ if(threadIdx.x<o) sh[threadIdx.x]=fmaxf(sh[threadIdx.x],sh[threadIdx.x+o]); __syncthreads(); }
    mx=sh[0]; __syncthreads();
    float sm=0; for(int v=threadIdx.x;v<V;v+=blockDim.x) sm+=expf(lr[v]-mx);
    sh[threadIdx.x]=sm; __syncthreads();
    for(int o=blockDim.x/2;o>0;o>>=1){ if(threadIdx.x<o) sh[threadIdx.x]+=sh[threadIdx.x+o]; __syncthreads(); }
    sm=sh[0]; float lse=mx+logf(sm);
    for(int v=threadIdx.x;v<V;v+=blockDim.x) dr[v]=(expf(lr[v]-mx)/sm)*invN;
    __syncthreads();
    if(threadIdx.x==0){ dr[tgt]-=invN; loss[t]=lse-lr[tgt]; }
}

/* C[M,N] += A[K,M]^T · B[K,N]  (acumula; beta=1). Com fp16w, C pode ser um
 * gradiente residente em fp16: acumula direto em fp16 (compute fp32). */
static void gemm_atb(int M, int N, int K, const float *A, const float *B, float *C) {
    ensure_cublas(); ensure_fp16();
    const float al=1.0f, be=1.0f;   /* C^T = B^T(N,K) · A(K,M) -> sgemm(N,T) */
    int Ch = g_fp16w && is_h16(C);
    if (g_fp16 || Ch) {
        size_t na=(size_t)K*M, nb=(size_t)K*N; ensure_half(na>nb?na:nb);
        e_f32_to_f16<<<(na+255)/256,256>>>(A, g_ha, na);
        e_f32_to_f16<<<(nb+255)/256,256>>>(B, g_hb, nb);
        int lt_ok=0;
#ifdef TN_HIPBLASLT
        lt_ok=lt_gemm(N,M,K,0,1,g_hb,g_ha,C,Ch,be);
#endif
        if (!lt_ok) {
            if (Ch)
                cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_T, N, M, K, &al,
                             g_hb, CUDA_R_16F, N, g_ha, CUDA_R_16F, M, &be,
                             C, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            else
                GEX_AB(CUBLAS_OP_N, CUBLAS_OP_T, g_hb, N, g_ha, M, be);
        }
    } else
        cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_T, N, M, K, &al, B, N, A, M, &be, C, N);
}

/* ---------------- forward on-device ---------------- */
/* tensores na ordem de mk(): 0=tok_emb; camada l base=1+13l:
 *   +0 ln1_g +2 Wqkv +3 bqkv +4 Wo +5 bo +6 ln2_g +8 W1 +9 b1 +10 W2 +11 b2 +12 W3
 * lnf_g em 1+13L. */
extern "C" int tn_cu_forward(TnConfig cfg, TnTensor *T, int nT,
                             const int *tokens, int Tn, float *out_logits) {
    int C = cfg.d_model, F = cfg.d_ff, V = cfg.vocab, L = cfg.n_layers;
    int H = cfg.n_heads, KV = cfg.n_kv_heads, hd = C / H, kvdim = KV * hd, W = C + 2 * kvdim;

    /* sobe pesos para o device */
    float **dW = (float **)malloc(sizeof(float *) * nT);
    for (int i = 0; i < nT; ++i) {
        CK(cudaMalloc((void **)&dW[i], (size_t)T[i].n * sizeof(float)));
        CK(cudaMemcpy(dW[i], T[i].p, (size_t)T[i].n * sizeof(float), cudaMemcpyHostToDevice));
    }
    int *dtok; CK(cudaMalloc((void **)&dtok, (size_t)Tn * sizeof(int)));
    CK(cudaMemcpy(dtok, tokens, (size_t)Tn * sizeof(int), cudaMemcpyHostToDevice));

    float *x, *nm, *qkv, *attn, *lse, *gate, *up, *hh, *ytmp, *fc2, *xf, *logits;
    CK(cudaMalloc((void **)&x,    (size_t)Tn * C * sizeof(float)));
    CK(cudaMalloc((void **)&nm,   (size_t)Tn * C * sizeof(float)));
    CK(cudaMalloc((void **)&qkv,  (size_t)Tn * W * sizeof(float)));
    CK(cudaMalloc((void **)&attn, (size_t)Tn * C * sizeof(float)));
    CK(cudaMalloc((void **)&lse,  (size_t)H * Tn * sizeof(float)));
    CK(cudaMalloc((void **)&gate, (size_t)Tn * F * sizeof(float)));
    CK(cudaMalloc((void **)&up,   (size_t)Tn * F * sizeof(float)));
    CK(cudaMalloc((void **)&hh,   (size_t)Tn * F * sizeof(float)));
    CK(cudaMalloc((void **)&ytmp, (size_t)Tn * C * sizeof(float)));
    CK(cudaMalloc((void **)&fc2,  (size_t)Tn * C * sizeof(float)));
    CK(cudaMalloc((void **)&xf,   (size_t)Tn * C * sizeof(float)));
    CK(cudaMalloc((void **)&logits, (size_t)Tn * V * sizeof(float)));

    int nC = Tn * C, nF = Tn * F;
    e_embed<<<(nC + 255) / 256, 256>>>(dtok, dW[0], x, Tn, C);

    for (int l = 0; l < L; ++l) {
        int b = 1 + 13 * l;
        float *ln1 = dW[b], *Wqkv = dW[b+2], *bqkv = dW[b+3], *Wo = dW[b+4], *bo = dW[b+5];
        float *ln2 = dW[b+6], *W1 = dW[b+8], *b1 = dW[b+9], *W2 = dW[b+10], *b2 = dW[b+11], *W3 = dW[b+12];
        e_rmsnorm<<<Tn, 256>>>(x, ln1, nm, NULL, Tn, C);
        gemm(Tn, W, C, nm, Wqkv, bqkv, qkv, 0);
        e_rope<<<Tn, 128>>>(qkv, Tn, Tn, C, H, KV, 0, 0);
        e_flash<<<dim3(H, Tn), hd>>>(qkv, lse, attn, 1, Tn, C, H, KV);
        gemm(Tn, C, C, attn, Wo, bo, ytmp, 0);
        e_add<<<(nC + 255) / 256, 256>>>(x, ytmp, nC);
        e_rmsnorm<<<Tn, 256>>>(x, ln2, nm, NULL, Tn, C);
        gemm(Tn, F, C, nm, W1, b1, gate, 0);
        gemm(Tn, F, C, nm, W3, NULL, up, 0);
        e_swiglu<<<(nF + 255) / 256, 256>>>(gate, up, hh, nF);
        gemm(Tn, C, F, hh, W2, b2, fc2, 0);
        e_add<<<(nC + 255) / 256, 256>>>(x, fc2, nC);
    }
    e_rmsnorm<<<Tn, 256>>>(x, dW[1 + 13 * L], xf, NULL, Tn, C);
    gemm(Tn, V, C, xf, dW[0], NULL, logits, 1);   /* pesos atados */
    CK(cudaGetLastError());
    CK(cudaMemcpy(out_logits, logits, (size_t)Tn * V * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(x); cudaFree(nm); cudaFree(qkv); cudaFree(attn); cudaFree(lse);
    cudaFree(gate); cudaFree(up); cudaFree(hh); cudaFree(ytmp); cudaFree(fc2);
    cudaFree(xf); cudaFree(logits); cudaFree(dtok);
    for (int i = 0; i < nT; ++i) cudaFree(dW[i]);
    free(dW);
    return 1;
}

#define DZERO(p,n) e_zero<<<((size_t)(n)+255)/256,256>>>(p,(int)(n))
#define DADD(a,b,n) e_add<<<((size_t)(n)+255)/256,256>>>(a,b,(int)(n))
#define DCOPY(d,s,n) e_copy<<<((size_t)(n)+255)/256,256>>>(d,s,(int)(n))

/* AdamW no device (decay desacoplado), com 'scale' do gradient clipping */
__global__ void e_adamw(float *p, const float *g, float *m, float *v, int n,
                        float lr, float b1, float b2, float eps, float wd,
                        float bc1, float bc2, float scale) {
    int i = blockIdx.x*blockDim.x+threadIdx.x; if (i>=n) return;
    float gi = g[i]*scale;
    float mi = m[i] = b1*m[i] + (1-b1)*gi;
    float vi = v[i] = b2*v[i] + (1-b2)*gi*gi;
    float upd = (mi/bc1)/(sqrtf(vi/bc2)+eps);
    if (wd>0) upd += wd*p[i];
    p[i] -= lr*upd;
}
/* AdamW 8-bit ROBUSTO: m em int8 linear (absmax/bloco); v em uint8 no domínio
 * LOG (faixa fixa [2^-40, 2^4]) — nunca subflui a zero, então sqrt(v) não
 * explode (o erro de quantização de v vira ~6% em sqrt(v), que o Adam tolera).
 * blockDim=256. Memória dos estados: 16 B/param -> ~2 B/param. */
__global__ void e_adamw8(float *p, const float *g, signed char *mq, unsigned char *vq,
                         float *ms, int n, float lr, float b1, float b2,
                         float eps, float wd, float bc1, float bc2, float scale) {
    const float LMIN = -40.0f, LRANGE = 44.0f;   /* log2(v) em [-40, 4] */
    int d = threadIdx.x, i = blockIdx.x*256 + d, blk = blockIdx.x;
    __shared__ float am[256];
    float mscale = ms[blk]/127.0f;
    float gi = (i<n) ? g[i]*scale : 0.0f;
    float m = (i<n) ? mq[i]*mscale : 0.0f;                       /* dequant m (linear) */
    float v = (i<n) ? exp2f((vq[i]/255.0f)*LRANGE + LMIN) : 0.0f; /* dequant v (log) */
    m = b1*m + (1-b1)*gi;
    v = b2*v + (1-b2)*gi*gi;
    if (i<n) {
        float upd = (m/bc1)/(sqrtf(v/bc2)+eps);
        if (wd>0) upd += wd*p[i];
        p[i] -= lr*upd;
    }
    am[d] = fabsf(m); __syncthreads();                          /* absmax de m no bloco */
    for (int o=128;o>0;o>>=1){ if(d<o) am[d]=fmaxf(am[d],am[d+o]); __syncthreads(); }
    float nm = am[0]; if (d==0) ms[blk]=nm;
    if (i<n) {
        mq[i] = (signed char)lroundf(m/(nm>0?nm:1.0f)*127.0f);   /* requant m */
        float q = (log2f(fmaxf(v,1e-20f)) - LMIN)/LRANGE*255.0f; /* requant v (log) */
        vq[i] = (unsigned char)lroundf(q<0?0:(q>255?255:q));
    }
}
/* hash inteiro barato p/ arredondamento estocástico (Wang/PCG-like) */
__device__ static inline unsigned e_hash(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}
/* fp32 -> fp16 com arredondamento ESTOCÁSTICO: injeta ruído uniforme nos 13
 * bits de mantissa descartados e trunca em direção a zero. Sem isso, as
 * atualizações tardias (lr pequeno) são menores que o quantum do fp16 e o
 * peso congela; com SR o valor esperado é exato. */
__device__ static inline __half e_sr_half(float x, unsigned r) {
    union { float f; unsigned u; } v; v.f = x;
    if (((v.u >> 23) & 0xff) < 0xff) v.u += (r & 0x1fffu);   /* não corrompe inf/nan */
    return __float2half_rz(v.f);
}
/* Adam8 para tensores com peso FP16 e grad FP32: mesma quantização dos
 * momentos; grad chega escalado por loss_scale (desfeito via 'scale'); escrita
 * do peso com arredondamento estocástico. */
__global__ void e_adamw8h(__half *p, const float *g, signed char *mq, unsigned char *vq,
                          float *ms, int n, float lr, float b1, float b2,
                          float eps, float wd, float bc1, float bc2, float scale,
                          unsigned seed) {
    const float LMIN = -40.0f, LRANGE = 44.0f;
    int d = threadIdx.x, i = blockIdx.x*256 + d, blk = blockIdx.x;
    __shared__ float am[256];
    float mscale = ms[blk]/127.0f;
    float gi = (i<n) ? g[i]*scale : 0.0f;
    float m = (i<n) ? mq[i]*mscale : 0.0f;
    float v = (i<n) ? exp2f((vq[i]/255.0f)*LRANGE + LMIN) : 0.0f;
    m = b1*m + (1-b1)*gi;
    v = b2*v + (1-b2)*gi*gi;
    if (i<n) {
        float pi = __half2float(p[i]);
        float upd = (m/bc1)/(sqrtf(v/bc2)+eps);
        if (wd>0) upd += wd*pi;
        p[i] = e_sr_half(pi - lr*upd, e_hash((unsigned)i*2654435761u ^ seed));
    }
    am[d] = fabsf(m); __syncthreads();
    for (int o=128;o>0;o>>=1){ if(d<o) am[d]=fmaxf(am[d],am[d+o]); __syncthreads(); }
    float nm = am[0]; if (d==0) ms[blk]=nm;
    if (i<n) {
        mq[i] = (signed char)lroundf(m/(nm>0?nm:1.0f)*127.0f);
        float q = (log2f(fmaxf(v,1e-20f)) - LMIN)/LRANGE*255.0f;
        vq[i] = (unsigned char)lroundf(q<0?0:(q>255?255:q));
    }
}
/* soma de quadrados (norma global do gradiente) */
__global__ void e_sumsq(const float *g, int n, float *acc) {
    __shared__ float sh[256];
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    sh[threadIdx.x] = (i<n) ? g[i]*g[i] : 0.0f; __syncthreads();
    for (int o=blockDim.x/2;o>0;o>>=1){ if(threadIdx.x<o) sh[threadIdx.x]+=sh[threadIdx.x+o]; __syncthreads(); }
    if (threadIdx.x==0) atomicAdd(acc, sh[0]);
}
/* soma de quadrados de um gradiente fp16 (grad escalado; desescala no host) */
__global__ void e_sumsq_h(const __half *g, int n, float *acc) {
    __shared__ float sh[256];
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    float x = (i<n) ? __half2float(g[i]) : 0.0f;
    sh[threadIdx.x] = x*x; __syncthreads();
    for (int o=blockDim.x/2;o>0;o>>=1){ if(threadIdx.x<o) sh[threadIdx.x]+=sh[threadIdx.x+o]; __syncthreads(); }
    if (threadIdx.x==0) atomicAdd(acc, sh[0]);
}
/* acumula a loss da sequência no device: sum_t(dloss[t]) * invnval -> *acc.
 * Evita o D2H + sync por sequência (1 sync/passo em vez de B). */
__global__ void e_lossacc(const float *dloss, int T, float invnval, float *acc) {
    __shared__ float sh[256];
    float s = 0;
    for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<T; i+=gridDim.x*blockDim.x) s += dloss[i];
    sh[threadIdx.x] = s; __syncthreads();
    for (int o=blockDim.x/2;o>0;o>>=1){ if(threadIdx.x<o) sh[threadIdx.x]+=sh[threadIdx.x+o]; __syncthreads(); }
    if (threadIdx.x==0) atomicAdd(acc, sh[0]*invnval);
}

/* ---- arena de ativações (alocada uma vez, dimensionada a Smax) ---- */
typedef struct {
    int C,F,V,L,H,KV,W,Smax;
    float *xc,*res1,*nm1,*nm2,*rs1,*rs2,*qkvc,*attnc,*lsec,*gatec,*upc,*hhc,*xf,*rsf,*logits,*fc2,*ytmp;
    float *dxf,*dstream,*dres1,*dh,*dgate,*dup,*dnm,*dnm2,*dattn,*dqkv,*adot,*aprob,*ads,*dlog,*dloss;
} Arena;

/* alocação checada: modelos grandes (xl15) chegam perto do limite da VRAM —
 * um malloc silenciosamente nulo viraria crash dentro de um kernel */
static void arena_free(Arena *a);
#define AK(p,b) do { if (cudaMalloc((void**)&(p),(b)) != cudaSuccess) { \
    failed_bytes=(b); failed_line=__LINE__; goto fail; } } while(0)

static int arena_alloc(Arena *a, TnConfig cfg, int Smax) {
    memset(a, 0, sizeof(*a));
    size_t failed_bytes=0; int failed_line=0;
    a->C=cfg.d_model; a->F=cfg.d_ff; a->V=cfg.vocab; a->L=cfg.n_layers;
    a->H=cfg.n_heads; a->KV=cfg.n_kv_heads; a->Smax=Smax;
    int C=a->C,F=a->F,V=a->V,L=a->L,H=a->H; a->W=C+2*a->KV*(C/H);
    size_t sC=(size_t)Smax*C, sF=(size_t)Smax*F, sW=(size_t)Smax*a->W;
    /* Checkpointing de ativações: só o fluxo residual de cada camada permanece.
     * QKV/MLP/norm da camada corrente usam scratch e são recomputados no
     * backward. Isso troca ~1 forward extra por microbatches muito maiores. */
    AK(a->xc,(size_t)(L+1)*sC*4);
    AK(a->res1,sC*4); AK(a->nm1,sC*4); AK(a->nm2,sC*4);
    AK(a->rs1,(size_t)Smax*4); AK(a->rs2,(size_t)Smax*4);
    AK(a->qkvc,sW*4); AK(a->attnc,sC*4);
    AK(a->lsec,(size_t)H*Smax*4);
    AK(a->gatec,sF*4); AK(a->upc,sF*4); AK(a->hhc,sF*4);
    AK(a->xf,sC*4); AK(a->rsf,(size_t)Smax*4); AK(a->logits,(size_t)Smax*V*4);
    AK(a->fc2,sC*4); AK(a->ytmp,sC*4);
    AK(a->dxf,sC*4); AK(a->dstream,sC*4); AK(a->dres1,sC*4);
    AK(a->dh,sF*4); AK(a->dgate,sF*4); AK(a->dup,sF*4);
    AK(a->dnm,sC*4); AK(a->dnm2,sC*4); AK(a->dattn,sC*4);
    AK(a->dqkv,sW*4); AK(a->adot,(size_t)H*Smax*4);
    AK(a->aprob,(size_t)H*Smax*cfg.max_seq*4);
    AK(a->ads,(size_t)H*Smax*cfg.max_seq*4);
    AK(a->dlog,(size_t)Smax*V*4); AK(a->dloss,(size_t)Smax*4);
    return 1;
fail:
    fprintf(stderr,"gpu_engine: sem VRAM p/ arena (%.0f MB) @ linha %d\n",
            (double)failed_bytes/1048576.0, failed_line);
    arena_free(a);
    memset(a, 0, sizeof(*a));
    return 0;
}
static void arena_free(Arena *a) {
    cudaFree(a->xc);cudaFree(a->res1);cudaFree(a->nm1);cudaFree(a->nm2);cudaFree(a->rs1);cudaFree(a->rs2);
    cudaFree(a->qkvc);cudaFree(a->attnc);cudaFree(a->lsec);cudaFree(a->gatec);cudaFree(a->upc);cudaFree(a->hhc);
    cudaFree(a->xf);cudaFree(a->rsf);cudaFree(a->logits);cudaFree(a->fc2);cudaFree(a->ytmp);
    cudaFree(a->dxf);cudaFree(a->dstream);cudaFree(a->dres1);cudaFree(a->dh);cudaFree(a->dgate);cudaFree(a->dup);
    cudaFree(a->dnm);cudaFree(a->dnm2);cudaFree(a->dattn);cudaFree(a->dqkv);cudaFree(a->adot);
    cudaFree(a->aprob);cudaFree(a->ads);cudaFree(a->dlog);cudaFree(a->dloss);
}

/* núcleo: forward (cacheia) + cross-entropy(invN) + backward, ACUMULANDO em dG.
 * Não zera dG (o chamador zera por batch). loss por linha fica em a->dloss. */
static void eng_core(Arena *a, float **dW, float **dG, const int *dtok, const int *dtgt,
                     int B, int T, float invN) {
    static int prof_done=0;
    int prof=!prof_done && getenv("TINER_PROFILE");
    double pt[5]={0};
    double prof_recompute=0, prof_layer_bwd=0;
    double prof_mlp=0,prof_wo=0,prof_flash=0,prof_qkv=0;
    auto stamp=[&](){ cudaDeviceSynchronize(); return
        std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    if(prof) pt[0]=stamp();
    int C=a->C,F=a->F,V=a->V,L=a->L,H=a->H,KV=a->KV,W=a->W,hd=C/H;
    int R=B*T;
    size_t nC=(size_t)R*C, nF=(size_t)R*F, nW=(size_t)R*W;
    e_embed<<<(nC+255)/256,256>>>(dtok, dW[0], a->xc, R, C);
    for (int l=0;l<L;++l){ int b=1+13*l;
        float *xin=a->xc+(size_t)l*nC, *xo=a->xc+(size_t)(l+1)*nC;
        DCOPY(xo,xin,nC);
        e_rmsnorm<<<R,256>>>(xo, dW[b], a->nm1, a->rs1, R, C);
        gemm(R,W,C, a->nm1, dW[b+2], dW[b+3], a->qkvc, 0);
        e_rope<<<R,128>>>(a->qkvc, R, T, C, H, KV, 0, 0);
        e_flash<<<dim3(H,R),hd>>>(a->qkvc, a->lsec, a->attnc, B, T, C, H, KV);
        gemm(R,C,C, a->attnc, dW[b+4], dW[b+5], a->ytmp, 0);
        DADD(xo, a->ytmp, nC);
        e_rmsnorm<<<R,256>>>(xo, dW[b+6], a->nm2, a->rs2, R, C);
        gemm(R,F,C, a->nm2, dW[b+8], dW[b+9], a->gatec, 0);
        gemm(R,F,C, a->nm2, dW[b+12], NULL, a->upc, 0);
        e_swiglu<<<(nF+255)/256,256>>>(a->gatec, a->upc, a->hhc, nF);
        gemm(R,C,F, a->hhc, dW[b+10], dW[b+11], a->fc2, 0);
        DADD(xo, a->fc2, nC);
    }
    if(prof) pt[1]=stamp();
    e_rmsnorm<<<R,256>>>(a->xc+(size_t)L*nC, dW[1+13*L], a->xf, a->rsf, R, C);
    gemm(R,V,C, a->xf, dW[0], NULL, a->logits, 1);
    e_cross_entropy<<<R,256>>>(a->logits, dtgt, a->dlog, a->dloss, R, V, invN);
    if(prof) pt[2]=stamp();

    gemm(R,C,V, a->dlog, dW[0], NULL, a->dxf, 0);
    gemm_atb(V,C,R, a->dlog, a->xf, dG[0]);
    e_rmsnorm_bwd<<<R,256>>>(a->dxf, a->xc+(size_t)L*nC, dW[1+13*L], a->rsf, dG[1+13*L], a->dstream, 0, R, C);
    if(prof) pt[3]=stamp();
    for (int l=L-1;l>=0;--l){ int b=1+13*l;
        double layer_t0=prof?stamp():0;
        /* Recria as ativações da camada l a partir do checkpoint residual. */
        float *xin=a->xc+(size_t)l*nC;
        DCOPY(a->res1,xin,nC);
        e_rmsnorm<<<R,256>>>(a->res1,dW[b],a->nm1,a->rs1,R,C);
        gemm(R,W,C,a->nm1,dW[b+2],dW[b+3],a->qkvc,0);
        e_rope<<<R,128>>>(a->qkvc,R,T,C,H,KV,0,0);
        e_flash<<<dim3(H,R),hd>>>(a->qkvc,a->lsec,a->attnc,B,T,C,H,KV);
        gemm(R,C,C,a->attnc,dW[b+4],dW[b+5],a->ytmp,0);
        DADD(a->res1,a->ytmp,nC);
        e_rmsnorm<<<R,256>>>(a->res1,dW[b+6],a->nm2,a->rs2,R,C);
        gemm(R,F,C,a->nm2,dW[b+8],dW[b+9],a->gatec,0);
        gemm(R,F,C,a->nm2,dW[b+12],NULL,a->upc,0);
        e_swiglu<<<(nF+255)/256,256>>>(a->gatec,a->upc,a->hhc,nF);
        double layer_t1=prof?stamp():0;
        if(prof) prof_recompute += layer_t1-layer_t0;

        DCOPY(a->dres1, a->dstream, nC);
        gemm_atb(F,C,R, a->hhc, a->dstream, dG[b+10]);
        e_colsum<<<(C+255)/256,256>>>(a->dstream, dG[b+11], R, C);
        gemm(R,F,C, a->dstream, dW[b+10], NULL, a->dh, 1);
        e_swiglu_bwd<<<(nF+255)/256,256>>>(a->gatec, a->upc, a->dh, a->dgate, a->dup, nF);
        gemm_atb(C,F,R, a->nm2, a->dgate, dG[b+8]);
        e_colsum<<<(F+255)/256,256>>>(a->dgate, dG[b+9], R, F);
        gemm(R,C,F, a->dgate, dW[b+8], NULL, a->dnm, 1);
        gemm_atb(C,F,R, a->nm2, a->dup, dG[b+12]);
        gemm(R,C,F, a->dup, dW[b+12], NULL, a->dnm2, 1);
        DADD(a->dnm, a->dnm2, nC);
        e_rmsnorm_bwd<<<R,256>>>(a->dnm, a->res1, dW[b+6], a->rs2, dG[b+6], a->dres1, 1, R, C);
        double layer_t2=prof?stamp():0; if(prof) prof_mlp+=layer_t2-layer_t1;
        gemm_atb(C,C,R, a->attnc, a->dres1, dG[b+4]);
        e_colsum<<<(C+255)/256,256>>>(a->dres1, dG[b+5], R, C);
        gemm(R,C,C, a->dres1, dW[b+4], NULL, a->dattn, 1);
        double layer_t3=prof?stamp():0; if(prof) prof_wo+=layer_t3-layer_t2;
        DZERO(a->dqkv, nW);
        e_attn_dot<<<dim3(H,R),hd>>>(a->attnc,a->dattn,a->adot,R,C,H);
        e_flash_bwd_q<<<dim3(H,R),hd>>>(a->qkvc,a->lsec,a->attnc,a->dattn,a->adot,
                                        a->aprob,a->ads,a->dqkv,B,T,C,H,KV);
        e_flash_bwd_kv<<<dim3(KV,R),hd>>>(a->qkvc,a->dattn,a->aprob,a->ads,a->dqkv,B,T,C,H,KV);
        double layer_t4=prof?stamp():0; if(prof) prof_flash+=layer_t4-layer_t3;
        e_rope<<<R,128>>>(a->dqkv, R, T, C, H, KV, 0, 1);
        gemm_atb(C,W,R, a->nm1, a->dqkv, dG[b+2]);
        e_colsum<<<(W+255)/256,256>>>(a->dqkv, dG[b+3], R, W);
        gemm(R,C,W, a->dqkv, dW[b+2], NULL, a->dnm, 1);
        e_rmsnorm_bwd<<<R,256>>>(a->dnm, xin, dW[b], a->rs1, dG[b], a->dres1, 1, R, C);
        DCOPY(a->dstream, a->dres1, nC);
        if(prof) { double layer_t5=stamp(); prof_qkv+=layer_t5-layer_t4; prof_layer_bwd+=layer_t5-layer_t1; }
    }
    e_embed_bwd<<<(nC+255)/256,256>>>(dtok, a->dstream, dG[0], R, C);
    if(prof) {
        pt[4]=stamp(); prof_done=1;
        fprintf(stderr,"gpu_engine profile: forward=%.3fs logits=%.3fs out_bwd=%.3fs "
                "recompute=%.3fs layer_bwd=%.3fs total_layers=%.3fs\n",
                pt[1]-pt[0],pt[2]-pt[1],pt[3]-pt[2],
                prof_recompute,prof_layer_bwd,pt[4]-pt[3]);
        fprintf(stderr,"gpu_engine profile bwd: mlp=%.3fs wo=%.3fs flash=%.3fs qkv_norm=%.3fs\n",
                prof_mlp,prof_wo,prof_flash,prof_qkv);
    }
}

static double sum_loss(Arena *a, int T, int nval) {
    float *hl=(float*)malloc(T*4); cudaMemcpy(hl,a->dloss,T*4,cudaMemcpyDeviceToHost);
    double s=0; for(int i=0;i<T;++i)s+=hl[i]; free(hl); return s/(nval?nval:1);
}

/* validação isolada: aloca tudo, 1 forward+backward, copia grads p/ host */
extern "C" int tn_cu_fwd_bwd(TnConfig cfg, TnTensor *Tt, int nT,
                             const int *tokens, const int *targets, int Tn, float *out_loss) {
    Arena a; if (!arena_alloc(&a, cfg, Tn)) return 0;
    float **dW=(float**)malloc(sizeof(float*)*nT), **dG=(float**)malloc(sizeof(float*)*nT);
    for (int i=0;i<nT;++i){ CK(cudaMalloc((void**)&dW[i],(size_t)Tt[i].n*4)); CK(cudaMemcpy(dW[i],Tt[i].p,(size_t)Tt[i].n*4,cudaMemcpyHostToDevice));
                            CK(cudaMalloc((void**)&dG[i],(size_t)Tt[i].n*4)); DZERO(dG[i],Tt[i].n); }
    int *dtok,*dtgt; CK(cudaMalloc((void**)&dtok,Tn*4)); CK(cudaMemcpy(dtok,tokens,Tn*4,cudaMemcpyHostToDevice));
    CK(cudaMalloc((void**)&dtgt,Tn*4)); CK(cudaMemcpy(dtgt,targets,Tn*4,cudaMemcpyHostToDevice));
    int nval=0; for(int i=0;i<Tn;++i) if(targets[i]>=0) nval++;
    eng_core(&a, dW, dG, dtok, dtgt, 1, Tn, 1.0f/(nval?nval:1));
    CK(cudaDeviceSynchronize());
    *out_loss = (float)sum_loss(&a, Tn, nval);
    for (int i=0;i<nT;++i) CK(cudaMemcpy(Tt[i].g, dG[i], (size_t)Tt[i].n*4, cudaMemcpyDeviceToHost));
    for (int i=0;i<nT;++i){ cudaFree(dW[i]); cudaFree(dG[i]); }
    cudaFree(dtok); cudaFree(dtgt); free(dW); free(dG); arena_free(&a);
    return 1;
}

/* ================= motor PERSISTENTE (pesos+adam residentes) =================
 * IMPORTANTE: o ROCm no Windows limita o NÚMERO de alocações de device (~1500),
 * não só o total de bytes. Um modelo de ~1.5B tem ~400 tensores; 5 buffers cada
 * (peso, grad, m, v, escala) estouraria o limite. Por isso os buffers ficam em
 * POUCOS SLABS grandes e cada tensor recebe uma fatia por offset. */
static struct {
    int ready, nT; TnConfig cfg; Arena a;
    float **dW, **dG; signed char **dM; unsigned char **dV; float **mS;  /* Adam 8-bit: m int8+escala, v uint8 log */
    unsigned char *isb;                    /* tensor i está em fp16 (fp16w)? */
    /* slabs (uma alocação cada): pesos/grads fp16 (big) e fp32 (small), + Adam */
    void *slabW16, *slabG16; float *slabW32, *slabG32;
    signed char *slabM; unsigned char *slabV; float *slabS;
    size_t nBig, nSmall;                   /* elementos nos slabs fp16/fp32 (p/ zerar grads) */
    float *stage; size_t stagecap;         /* staging fp32 p/ subir/baixar tensores fp16 */
    int *tn; long step;
    int *dtokB, *dtgtB; size_t batchcap;   /* batch inteiro num H2D só */
    int microbatch;                        /* sequências simultâneas na arena */
    float *dnorm, *dlossacc;               /* acumuladores no device (1 sync/passo) */
} E = {0};

static void dbg_vram(const char *tag) {
    size_t fr=0,tot=0;
    if (cudaMemGetInfo(&fr,&tot)==cudaSuccess)
        fprintf(stderr,"gpu_engine: [%s] VRAM livre %.2f GB / %.2f GB (uso %.2f)\n",
                tag, fr/1073741824.0, tot/1073741824.0, (tot-fr)/1073741824.0);
}

extern "C" int tn_cu_train_begin(TnConfig cfg, TnTensor *Tt, int nT) {
    if (!tn_cu_init()) return 0;
    /* Mantém aproximadamente 4096 tokens por chamada: seq128->mb32,
     * seq512->mb8, seq1024->mb4. O batch real limita isso no train_step. */
    E.microbatch = g_microbatch ? g_microbatch :
        (g_fp16w ? (4096/cfg.max_seq < 1 ? 1 : (4096/cfg.max_seq > 32 ? 32 : 4096/cfg.max_seq)) : 1);
    if (E.microbatch < 1) E.microbatch = 1;
    dbg_vram("antes arena");
    if (!arena_alloc(&E.a, cfg, cfg.max_seq * E.microbatch)) {
        if (E.microbatch == 1) return 0;
        fprintf(stderr,"gpu_engine: microbatch %d nao coube; tentando microbatch 1\n", E.microbatch);
        E.microbatch = 1;
        if (!arena_alloc(&E.a, cfg, cfg.max_seq)) return 0;
    }
    dbg_vram("apos arena");
    fprintf(stderr,"gpu_engine: microbatch GPU efetivo=%d (%d tokens por chamada)\n",
            E.microbatch, cfg.max_seq * E.microbatch);
    E.cfg=cfg; E.nT=nT; E.step=0;
    E.dW=(float**)malloc(sizeof(float*)*nT); E.dG=(float**)malloc(sizeof(float*)*nT);
    E.dM=(signed char**)malloc(sizeof(void*)*nT); E.dV=(unsigned char**)malloc(sizeof(void*)*nT);
    E.mS=(float**)malloc(sizeof(float*)*nT);
    E.tn=(int*)malloc(sizeof(int)*nT);
    E.isb=(unsigned char*)malloc(nT);
    E.stage=NULL; E.stagecap=0;
    h16_clear();

    /* passo 1: classificar cada tensor (fp16 grande vs fp32) e somar os tamanhos
     * dos slabs. Offsets alinhados a 16 elementos (cuBLAS fp16 gosta de >=16 B). */
    #define ALN16(x) (((size_t)(x)+15u)&~(size_t)15u)
    size_t nBig=0, nSmall=0, nAll=0, nBlk=0, stageMax=0;
    for (int i=0;i<nT;++i){
        E.tn[i]=Tt[i].n;
        int off = (i-1)%13;   /* layout de mk(): base da camada l = 1+13l */
        int big = g_fp16w && i>=1 && i<1+13*cfg.n_layers &&
                  (off==2||off==4||off==8||off==10||off==12);  /* Wqkv,Wo,W1,W2,W3 */
        E.isb[i]=(unsigned char)big;
        size_t an=ALN16(Tt[i].n), anb=ALN16((Tt[i].n+255)/256);
        if (big){ nBig+=an; if((size_t)Tt[i].n>stageMax) stageMax=Tt[i].n; }
        else      nSmall+=an;
        nAll+=an; nBlk+=anb;
    }
    /* passo 2: alocar os SLABS (poucas alocações) */
    int bad=0; cudaError_t e=cudaSuccess;
    if (nBig  && (e=cudaMalloc(&E.slabW16,nBig*2))!=cudaSuccess) bad=1;
    if (!bad && nBig  && (e=cudaMalloc(&E.slabG16,nBig*4))!=cudaSuccess) bad=2;
    if (!bad && nSmall&& (e=cudaMalloc((void**)&E.slabW32,nSmall*4))!=cudaSuccess) bad=3;
    if (!bad && nSmall&& (e=cudaMalloc((void**)&E.slabG32,nSmall*4))!=cudaSuccess) bad=4;
    if (!bad && (e=cudaMalloc((void**)&E.slabM,nAll))!=cudaSuccess) bad=5;
    if (!bad && (e=cudaMalloc((void**)&E.slabV,nAll))!=cudaSuccess) bad=6;
    if (!bad && (e=cudaMalloc((void**)&E.slabS,nBlk*4))!=cudaSuccess) bad=7;
    if (!bad && stageMax && (e=cudaMalloc((void**)&E.stage,stageMax*4))!=cudaSuccess) bad=8;
    if (bad){
        fprintf(stderr,"gpu_engine: falha ao alocar slab %d: %s "
                "(peso16+grad32=%.2fGB fp32=%.2fGB adam=%.2fGB)\n", bad, cudaGetErrorString(e),
                nBig*6.0/1073741824.0, nSmall*8.0/1073741824.0, (nAll*2.0+nBlk*4.0)/1073741824.0);
        dbg_vram("na falha"); return 0;
    }
    E.stagecap=stageMax; E.nBig=nBig; E.nSmall=nSmall;
    /* zera os estados do Adam de uma vez (memsets grandes em vez de por-tensor) */
    cudaMemset(E.slabM,0,nAll); cudaMemset(E.slabV,0,nAll); cudaMemset(E.slabS,0,nBlk*4);

    /* passo 3: fatiar os slabs por offset e subir os pesos */
    size_t oBig=0, oSmall=0, oAll=0, oBlk=0;
    for (int i=0;i<nT;++i){
        size_t n=Tt[i].n, an=ALN16(n), anb=ALN16((n+255)/256);
        E.dM[i]=E.slabM+oAll; E.dV[i]=E.slabV+oAll; E.mS[i]=E.slabS+oBlk;
        oAll+=an; oBlk+=anb;
        if (E.isb[i]){
            E.dW[i]=(float*)((__half*)E.slabW16+oBig);
            E.dG[i]=(float*)E.slabG16+oBig;
            oBig+=an;
            cudaMemcpy(E.stage,Tt[i].p,n*4,cudaMemcpyHostToDevice);
            e_f32_to_f16<<<(n+255)/256,256>>>(E.stage,(__half*)E.dW[i],n);
            h16_add(E.dW[i]);
        } else {
            E.dW[i]=E.slabW32+oSmall; E.dG[i]=E.slabG32+oSmall;
            oSmall+=an;
            cudaMemcpy(E.dW[i],Tt[i].p,n*4,cudaMemcpyHostToDevice);
        }
    }
    #undef ALN16
    E.dtokB=NULL; E.dtgtB=NULL; E.batchcap=0;   /* batch alocado preguiçosamente */
    cudaMalloc((void**)&E.dnorm,4); cudaMalloc((void**)&E.dlossacc,4);
    g_lscale = 1.0f;                             /* gradientes grandes são FP32 */
    { size_t fr=0,tot=0;
      if (cudaMemGetInfo(&fr,&tot)==cudaSuccess)
          fprintf(stderr,"gpu_engine: VRAM em uso apos alocar: %.2f / %.2f GB\n",
                  (tot-fr)/1073741824.0, tot/1073741824.0); }
    E.ready=1; return 1;
}

/* um passo de treino: B sequências (toks/tgts são [B*T]); fwd+bwd+AdamW no device.
 * Só os tokens entram e a loss sai. Retorna a loss média do batch. */
extern "C" float tn_cu_train_step(const int *toks, const int *tgts, int B, int T,
                                  float lr, float b1, float b2, float eps, float wd, float clip,
                                  float *out_gnorm) {
    if (!E.ready) return -1.0f;
    size_t need=(size_t)B*T;
    if (need > E.batchcap) { cudaFree(E.dtokB); cudaFree(E.dtgtB);
        cudaMalloc((void**)&E.dtokB,need*4); cudaMalloc((void**)&E.dtgtB,need*4); E.batchcap=need; }
    cudaMemcpy(E.dtokB, toks, need*4, cudaMemcpyHostToDevice);   /* batch inteiro: 1 H2D */
    cudaMemcpy(E.dtgtB, tgts, need*4, cudaMemcpyHostToDevice);
    if (E.nBig)   cudaMemset(E.slabG16, 0, E.nBig*4);           /* zera grads do batch */
    if (E.nSmall) cudaMemset(E.slabG32, 0, E.nSmall*4);         /* (1 memset por slab) */
    cudaMemset(E.dlossacc, 0, 4);
    int total_nval=0;
    for (size_t i=0;i<need;++i) if (tgts[i]>=0) total_nval++;
    if (!total_nval) total_nval=1;
    for (int s=0;s<B;s+=E.microbatch){
        int mb=E.microbatch; if (mb>B-s) mb=B-s;
        int rows=mb*T;
        /* Um GEMM usa M=mb*T. A atenção recebe mb,T separadamente para nunca
         * atravessar a fronteira entre duas sequências. */
        eng_core(&E.a, E.dW, E.dG, E.dtokB+(size_t)s*T, E.dtgtB+(size_t)s*T,
                 mb, T, g_lscale/(float)total_nval);
        e_lossacc<<<(rows+255)/256,256>>>(E.a.dloss, rows, 1.0f/total_nval, E.dlossacc);
    }
    /* norma global do gradiente (p/ clipping e exibição) — ESTE D2H é o único sync/passo */
    cudaMemset(E.dnorm, 0, 4);
    for (int i=0;i<E.nT;++i)
        e_sumsq<<<(E.tn[i]+255)/256,256>>>(E.dG[i], E.tn[i], E.dnorm);
    float sq; cudaMemcpy(&sq,E.dnorm,4,cudaMemcpyDeviceToHost);
    float gn=sqrtf(sq)/g_lscale;                                 /* desfaz o loss scale */
    float lossB; cudaMemcpy(&lossB,E.dlossacc,4,cudaMemcpyDeviceToHost);
    if (!(gn==gn) || gn>1e12f) {                                 /* overflow fp16: pula o passo */
        if (g_fp16w && g_lscale>1.0f) g_lscale*=0.5f;
        fprintf(stderr,"gpu_engine: grad nao-finito; loss scale -> %.0f (passo pulado)\n",(double)g_lscale);
        if (out_gnorm) *out_gnorm = 0.0f;
        return lossB;
    }
    float scale = (clip>0 && gn>clip) ? clip/(gn+1e-6f) : 1.0f;
    scale /= g_lscale;                                           /* grads chegam escalados ao Adam */
    if (out_gnorm) *out_gnorm = gn;
    E.step++;
    float bc1=1.0f-powf(b1,(float)E.step), bc2=1.0f-powf(b2,(float)E.step);
    for (int i=0;i<E.nT;++i) {
        if (E.isb[i])
            e_adamw8h<<<(E.tn[i]+255)/256,256>>>((__half*)E.dW[i], E.dG[i],
                E.dM[i], E.dV[i], E.mS[i], E.tn[i], lr, b1, b2, eps, wd, bc1, bc2, scale,
                (unsigned)E.step*2654435761u + (unsigned)i);
        else
            e_adamw8<<<(E.tn[i]+255)/256,256>>>(E.dW[i], E.dG[i], E.dM[i], E.dV[i], E.mS[i],
                E.tn[i], lr, b1, b2, eps, wd, bc1, bc2, scale);
    }
    return lossB;
}

/* baixa os pesos do device para o host (p/ salvar checkpoint) */
extern "C" void tn_cu_train_sync(TnTensor *Tt, int nT) {
    if (!E.ready) return;
    cudaDeviceSynchronize();
    for (int i=0;i<nT;++i) {
        if (E.isb[i]) {   /* fp16 -> fp32 via staging no device */
            e_f16_to_f32<<<((size_t)Tt[i].n+255)/256,256>>>((const __half*)E.dW[i], E.stage, (size_t)Tt[i].n);
            cudaMemcpy(Tt[i].p, E.stage, (size_t)Tt[i].n*4, cudaMemcpyDeviceToHost);
        } else
            cudaMemcpy(Tt[i].p, E.dW[i], (size_t)Tt[i].n*4, cudaMemcpyDeviceToHost);
    }
}

extern "C" void tn_cu_train_end(void) {
    if (!E.ready) return;
    cudaFree(E.slabW16); cudaFree(E.slabG16); cudaFree(E.slabW32); cudaFree(E.slabG32);
    cudaFree(E.slabM); cudaFree(E.slabV); cudaFree(E.slabS);
    E.slabW16=E.slabG16=NULL; E.slabW32=E.slabG32=NULL; E.slabM=NULL; E.slabV=NULL; E.slabS=NULL;
    free(E.dW);free(E.dG);free(E.dM);free(E.dV);free(E.mS);free(E.tn);free(E.isb);
    cudaFree(E.stage); E.stage=NULL; E.stagecap=0; h16_clear();
    cudaFree(E.dtokB);cudaFree(E.dtgtB);cudaFree(E.dnorm);cudaFree(E.dlossacc); arena_free(&E.a);
#ifdef TN_HIPBLASLT
    fprintf(stderr,"gpu_engine: hipBLASLt planos=%d chamadas=%ld fallback=%ld\n",
            g_ltpn,g_lt_calls,g_lt_fallbacks);
#endif
    E.ready=0;
}
