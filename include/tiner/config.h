/* tiner — transformer minúsculo em C
 * config.h — tipos e constantes globais
 */
#ifndef TINER_CONFIG_H
#define TINER_CONFIG_H

#include <stdint.h>
#include <stddef.h>

#define TN_EPS      1e-5f
#define TN_NAME_LEN 32

/* Hiperparâmetros do modelo. Tudo minúsculo por padrão para custo ~zero. */
typedef struct {
    int vocab;       /* tamanho do vocabulário (definido pelo tokenizador) */
    int d_model;     /* dimensão dos embeddings / fluxo residual           */
    int n_layers;    /* número de blocos transformer                       */
    int n_heads;     /* cabeças de query (d_model % n_heads == 0)          */
    int n_kv_heads;  /* cabeças de key/value (GQA; n_heads % n_kv_heads==0)*/
    int d_ff;        /* dimensão interna do MLP                            */
    int max_seq;     /* comprimento máximo de contexto                     */
} TnConfig;

/* Um tensor de parâmetro: dados + gradiente acumulado + tamanho. */
typedef struct {
    float *p;               /* parâmetros            */
    float *g;               /* gradientes (somados)  */
    int    n;               /* nº de elementos       */
    char   name[TN_NAME_LEN];
    /* quantização INT8 (inferência): quando q8!=NULL, p está em int8 por canal
     * de saída N: peso ~ q8 * qscale[n]. Economiza 4x de memória. */
    signed char *q8;        /* pesos int8 (n elementos) */
    float       *qscale;    /* escala por canal de saída (qN entradas) */
    int          qN, qK;    /* dims do matmul: N (saída) e K (entrada) */
} TnTensor;

static inline TnConfig tn_config_tiny(int vocab) {
    TnConfig c;
    c.vocab      = vocab;
    c.d_model    = 128;
    c.n_layers   = 4;
    c.n_heads    = 4;
    c.n_kv_heads = 2;     /* GQA: 2 grupos de 2 cabeças de query */
    c.d_ff       = 512;
    c.max_seq    = 128;
    return c;
}

static inline TnConfig tn_config_nano(int vocab) {
    TnConfig c;
    c.vocab      = vocab;
    c.d_model    = 64;
    c.n_layers   = 2;
    c.n_heads    = 2;
    c.n_kv_heads = 1;     /* GQA: 1 cabeça KV compartilhada por 2 de query */
    c.d_ff       = 256;
    c.max_seq    = 64;
    return c;
}

/* ~7M params (vocab 4k): chat com mais tópicos, ctx 512 */
static inline TnConfig tn_config_small(int vocab) {
    TnConfig c;
    c.vocab      = vocab;
    c.d_model    = 256;
    c.n_layers   = 6;
    c.n_heads    = 8;
    c.n_kv_heads = 2;
    c.d_ff       = 1024;
    c.max_seq    = 512;
    return c;
}

/* ~30M params (vocab 8k): o maior que treina confortável numa RTX 2060, ctx 1024 */
static inline TnConfig tn_config_base(int vocab) {
    TnConfig c;
    c.vocab      = vocab;
    c.d_model    = 512;
    c.n_layers   = 8;
    c.n_heads    = 8;
    c.n_kv_heads = 2;
    c.d_ff       = 2048;
    c.max_seq    = 1024;
    return c;
}

/* ~52M params (vocab 8k): o maior que treina BEM no limite da 2060 com dados
 * suficientes (over-training estilo LLaMA). Mais largo que o base, ctx 512. */
static inline TnConfig tn_config_large(int vocab) {
    TnConfig c;
    c.vocab      = vocab;
    c.d_model    = 640;
    c.n_layers   = 8;
    c.n_heads    = 10;
    c.n_kv_heads = 2;
    c.d_ff       = 2560;
    c.max_seq    = 512;
    return c;
}

/* ~1.5B params (vocab 32k; ~1.45B com vocab 8k): classe Qwen2.5-1.5B, hd=128.
 * Treina numa GPU de 16 GB (RX 9060 XT / RTX 4080) SOMENTE com --precision
 * fp16w (pesos fp16, grads fp32 e Adam8, ~8 B/param); em fp32 puro os estados de
 * treino (~15 GB) + ativações não cabem. */
static inline TnConfig tn_config_xl15(int vocab) {
    TnConfig c;
    c.vocab      = vocab;
    c.d_model    = 1536;
    c.n_layers   = 30;
    c.n_heads    = 12;
    c.n_kv_heads = 2;     /* GQA 6:1, kvdim=256 */
    c.d_ff       = 9216;
    c.max_seq    = 1024;
    return c;
}

/* ~1B params (vocab 32k): classe TinyLlama. NÃO treina/aloca numa RTX 2060 —
 * existe para documentar o limite e calcular memória (ver tiner-train --describe). */
static inline TnConfig tn_config_xl(int vocab) {
    TnConfig c;
    c.vocab      = vocab;
    c.d_model    = 2048;
    c.n_layers   = 22;
    c.n_heads    = 32;
    c.n_kv_heads = 4;
    c.d_ff       = 5632;
    c.max_seq    = 2048;
    return c;
}

/* contagem de parâmetros a partir da config (sem alocar nada) — casa com mk(). */
static inline long tn_config_num_params(TnConfig c) {
    long C = c.d_model, F = c.d_ff, V = c.vocab, L = c.n_layers;
    long hd = C / c.n_heads, kvdim = (long)c.n_kv_heads * hd, W = C + 2 * kvdim;
    long per = 6 * C + W + F + C * W + C * C + 3 * C * F;  /* por camada */
    return V * C + 2 * C + L * per;                         /* + tok_emb + lnf */
}

#endif /* TINER_CONFIG_H */
