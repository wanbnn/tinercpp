/* test_gpu_ops.cu — valida os kernels forward on-device (Stage B) contra a CPU,
 * rodando de verdade na GPU. Auto-contido: kernels + referência + checagem.
 * Build: nvcc -O2 -arch=sm_75 tests/test_gpu_ops.cu -o test_gpu_ops
 *        (ou via o alvo de teste do CMake quando -DTINER_BACKEND=cuda)
 *
 * Cobre: embedding gather, RMSNorm, RoPE (GQA), SwiGLU, residual add.
 * Cada um é o building block do motor on-GPU que elimina o H2D/D2H por GEMM.
 */
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){printf("cuda err %s @ %d\n",cudaGetErrorString(e),__LINE__);exit(1);} } while(0)
#define EPS 1e-5f

/* ---------------- kernels (device) ---------------- */

__global__ void k_embed(const int *tok, const float *emb, float *x, int T, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * C) return;
    int t = i / C, c = i % C;
    x[i] = emb[(size_t)tok[t] * C + c];
}

/* RMSNorm: um bloco por linha; redução do sum(x^2) em shared. out = x/rms*g */
__global__ void k_rmsnorm(const float *x, const float *g, float *out, float *rstd, int T, int C) {
    int t = blockIdx.x; if (t >= T) return;
    const float *xr = x + (size_t)t * C; float *or_ = out + (size_t)t * C;
    __shared__ float sh[256];
    float s = 0; for (int c = threadIdx.x; c < C; c += blockDim.x) s += xr[c] * xr[c];
    sh[threadIdx.x] = s; __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) { if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o]; __syncthreads(); }
    float rs = rsqrtf(sh[0] / C + EPS);
    if (threadIdx.x == 0 && rstd) rstd[t] = rs;
    for (int c = threadIdx.x; c < C; c += blockDim.x) or_[c] = xr[c] * rs * g[c];
}

__global__ void k_rope(float *qkv, int T, int C, int nq, int nkv, int pos0) {
    int t = blockIdx.x; if (t >= T) return;
    int hd = C / nq, kvdim = nkv * hd, W = C + 2 * kvdim, p = pos0 + t;
    float *row = qkv + (size_t)t * W;
    /* uma thread por par (cabeça,i) de Q e K */
    int nQpairs = nq * (hd / 2), nKpairs = nkv * (hd / 2);
    for (int idx = threadIdx.x; idx < nQpairs + nKpairs; idx += blockDim.x) {
        float *base; int j;
        if (idx < nQpairs) { int h = idx / (hd / 2); j = idx % (hd / 2); base = row + h * hd; }
        else { int k = idx - nQpairs; int h = k / (hd / 2); j = k % (hd / 2); base = row + C + h * hd; }
        float theta = powf(10000.0f, -2.0f * j / hd), ang = p * theta;
        float cs = cosf(ang), sn = sinf(ang);
        float a = base[2 * j], b = base[2 * j + 1];
        base[2 * j] = a * cs - b * sn; base[2 * j + 1] = a * sn + b * cs;
    }
}

__global__ void k_swiglu(const float *gate, const float *up, float *h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    float gt = gate[i], s = 1.0f / (1.0f + expf(-gt));
    h[i] = (gt * s) * up[i];
}

__global__ void k_add(float *a, const float *b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] += b[i];
}

/* ---------------- referências (host) ---------------- */
static void h_rmsnorm(const float *x, const float *g, float *out, int T, int C) {
    for (int t = 0; t < T; ++t) { const float *xr = x + t * C; float ss = 0;
        for (int c = 0; c < C; ++c) ss += xr[c] * xr[c];
        float rs = 1.0f / sqrtf(ss / C + EPS);
        for (int c = 0; c < C; ++c) out[t * C + c] = xr[c] * rs * g[c]; }
}
static void h_rope(float *qkv, int T, int C, int nq, int nkv, int pos0) {
    int hd = C / nq, kvdim = nkv * hd, W = C + 2 * kvdim;
    for (int t = 0; t < T; ++t) { int p = pos0 + t; float *row = qkv + t * W;
        for (int h = 0; h < nq; ++h) for (int j = 0; j < hd / 2; ++j) {
            float th = powf(10000.0f, -2.0f * j / hd), ang = p * th, cs = cosf(ang), sn = sinf(ang);
            float *q = row + h * hd; float a = q[2*j], b = q[2*j+1];
            q[2*j] = a*cs - b*sn; q[2*j+1] = a*sn + b*cs; }
        for (int h = 0; h < nkv; ++h) for (int j = 0; j < hd / 2; ++j) {
            float th = powf(10000.0f, -2.0f * j / hd), ang = p * th, cs = cosf(ang), sn = sinf(ang);
            float *k = row + C + h * hd; float a = k[2*j], b = k[2*j+1];
            k[2*j] = a*cs - b*sn; k[2*j+1] = a*sn + b*cs; } }
}
static float rnd(unsigned *s){*s=*s*1103515245u+12345u;return ((*s>>9)&0xFFFF)/65536.0f-0.5f;}
static double cmp(const float*a,const float*b,int n){double w=0;for(int i=0;i<n;++i){double d=fabs(a[i]-b[i]);if(d>w)w=d;}return w;}

template<class T> static T* dup(const T* h, int n){ T* d; CK(cudaMalloc(&d,(size_t)n*sizeof(T))); CK(cudaMemcpy(d,h,(size_t)n*sizeof(T),cudaMemcpyHostToDevice)); return d; }

int main(void) {
    unsigned s = 7; int fails = 0;
    int T = 40, C = 256, nq = 8, nkv = 2, hd = C/nq, W = C + 2*nkv*hd, F = 1024, V = 4000;

    /* embedding */
    { int *tok=(int*)malloc(T*4); for(int i=0;i<T;++i) tok[i]=rand()%V;
      float *emb=(float*)malloc((size_t)V*C*4); for(int i=0;i<V*C;++i) emb[i]=rnd(&s);
      float *xr=(float*)malloc((size_t)T*C*4), *xg=(float*)malloc((size_t)T*C*4);
      for(int t=0;t<T;++t)for(int c=0;c<C;++c) xr[t*C+c]=emb[(size_t)tok[t]*C+c];
      int *dt=dup(tok,T); float *de=dup(emb,V*C),*dx; CK(cudaMalloc(&dx,(size_t)T*C*4));
      k_embed<<<(T*C+255)/256,256>>>(dt,de,dx,T,C); CK(cudaGetLastError());
      CK(cudaMemcpy(xg,dx,(size_t)T*C*4,cudaMemcpyDeviceToHost));
      double d=cmp(xr,xg,T*C); printf("%s embedding |diff|=%.2e\n",d<1e-4?"[PASS]":"[FAIL]",d); fails+=d>=1e-4;
      cudaFree(dt);cudaFree(de);cudaFree(dx); free(tok);free(emb);free(xr);free(xg); }

    /* RMSNorm */
    { float *x=(float*)malloc((size_t)T*C*4),*g=(float*)malloc(C*4),*r=(float*)malloc((size_t)T*C*4),*gg=(float*)malloc((size_t)T*C*4);
      for(int i=0;i<T*C;++i)x[i]=rnd(&s); for(int i=0;i<C;++i)g[i]=rnd(&s)+1.0f;
      h_rmsnorm(x,g,r,T,C);
      float *dx=dup(x,T*C),*dg=dup(g,C),*dout; CK(cudaMalloc(&dout,(size_t)T*C*4));
      k_rmsnorm<<<T,256>>>(dx,dg,dout,NULL,T,C); CK(cudaGetLastError());
      CK(cudaMemcpy(gg,dout,(size_t)T*C*4,cudaMemcpyDeviceToHost));
      double d=cmp(r,gg,T*C); printf("%s RMSNorm   |diff|=%.2e\n",d<1e-3?"[PASS]":"[FAIL]",d); fails+=d>=1e-3;
      cudaFree(dx);cudaFree(dg);cudaFree(dout); free(x);free(g);free(r);free(gg); }

    /* RoPE */
    { float *q=(float*)malloc((size_t)T*W*4),*r=(float*)malloc((size_t)T*W*4),*gg=(float*)malloc((size_t)T*W*4);
      for(int i=0;i<T*W;++i){q[i]=rnd(&s);r[i]=q[i];}
      h_rope(r,T,C,nq,nkv,5);
      float *dq=dup(q,T*W);
      k_rope<<<T,128>>>(dq,T,C,nq,nkv,5); CK(cudaGetLastError());
      CK(cudaMemcpy(gg,dq,(size_t)T*W*4,cudaMemcpyDeviceToHost));
      double d=cmp(r,gg,T*W); printf("%s RoPE(GQA) |diff|=%.2e\n",d<1e-3?"[PASS]":"[FAIL]",d); fails+=d>=1e-3;
      cudaFree(dq); free(q);free(r);free(gg); }

    /* SwiGLU */
    { float *ga=(float*)malloc((size_t)T*F*4),*up=(float*)malloc((size_t)T*F*4),*r=(float*)malloc((size_t)T*F*4),*gg=(float*)malloc((size_t)T*F*4);
      for(int i=0;i<T*F;++i){ga[i]=rnd(&s);up[i]=rnd(&s);}
      for(int i=0;i<T*F;++i){float gt=ga[i],sg=1.0f/(1.0f+expf(-gt));r[i]=(gt*sg)*up[i];}
      float *dga=dup(ga,T*F),*dup_=dup(up,T*F),*dh; CK(cudaMalloc(&dh,(size_t)T*F*4));
      k_swiglu<<<(T*F+255)/256,256>>>(dga,dup_,dh,T*F); CK(cudaGetLastError());
      CK(cudaMemcpy(gg,dh,(size_t)T*F*4,cudaMemcpyDeviceToHost));
      double d=cmp(r,gg,T*F); printf("%s SwiGLU    |diff|=%.2e\n",d<1e-3?"[PASS]":"[FAIL]",d); fails+=d>=1e-3;
      cudaFree(dga);cudaFree(dup_);cudaFree(dh); free(ga);free(up);free(r);free(gg); }

    /* residual add */
    { int n=T*C; float *a=(float*)malloc((size_t)n*4),*b=(float*)malloc((size_t)n*4),*r=(float*)malloc((size_t)n*4),*gg=(float*)malloc((size_t)n*4);
      for(int i=0;i<n;++i){a[i]=rnd(&s);b[i]=rnd(&s);r[i]=a[i]+b[i];}
      float *da=dup(a,n),*db=dup(b,n);
      k_add<<<(n+255)/256,256>>>(da,db,n); CK(cudaGetLastError());
      CK(cudaMemcpy(gg,da,(size_t)n*4,cudaMemcpyDeviceToHost));
      double d=cmp(r,gg,n); printf("%s residual  |diff|=%.2e\n",d<1e-4?"[PASS]":"[FAIL]",d); fails+=d>=1e-4;
      cudaFree(da);cudaFree(db); free(a);free(b);free(r);free(gg); }

    printf("RESULT %s\n", fails?"FAIL":"OK");
    return fails ? 1 : 0;
}
