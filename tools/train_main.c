/* tiner-train — pré-treino (next-token) + tokenizador.
 *
 * Uso:
 *   tiner-train <corpus.txt> [opcoes]
 *     --out PREFIX      prefixo de saída (PREFIX.tnm, PREFIX.tok) [model]
 *     --vocab N         tamanho alvo do vocabulário               [512]
 *     --size PRESET     nano|tiny|small|base|large|xl|xl15        [nano]
 *     --precision P     fp32|fp16|fp16w (fp16w: pesos fp16, grads fp32
 *                       no device p/ modelos ~1.5B em 16 GB)      [fp32]
 *     --steps N         passos de otimização                      [2000]
 *     --seq T           comprimento de contexto (<= max_seq)      [64]
 *     --batch B         sequências por passo (acúmulo de grad)    [16]
 *     --microbatch B    sequências simultâneas na GPU (0=auto)    [0]
 *     --log-every N     intervalo das métricas de desempenho      [10]
 *     --lr X            learning rate de pico                     [3e-4]
 *     --max-bytes N     bytes do corpus usados                    [4194304]
 *     --tok FILE        carrega tokenizador existente (pula treino)
 *     --init PREFIX     continua de um checkpoint (PREFIX.tnm/.tok) — warm start
 *     --gradcheck       roda verificação numérica de gradiente e sai
 *     --no-save         benchmark: não baixa/grava checkpoint ao terminar
 */
#include "tiner/model.h"
#include "tiner/tokenizer.h"
#include "tiner/optim.h"
#include "tiner/backend.h"
#include "tiner/util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif

static double wall_seconds(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    LARGE_INTEGER now;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static const char *opt_str(int argc, char **argv, const char *k, const char *d) {
    for (int i = 1; i < argc - 1; ++i) if (!strcmp(argv[i], k)) return argv[i + 1];
    return d;
}
static int opt_int(int argc, char **argv, const char *k, int d) {
    const char *s = opt_str(argc, argv, k, NULL); return s ? atoi(s) : d;
}
static float opt_f(int argc, char **argv, const char *k, float d) {
    const char *s = opt_str(argc, argv, k, NULL); return s ? (float)atof(s) : d;
}
static int has_flag(int argc, char **argv, const char *k) {
    for (int i = 1; i < argc; ++i) if (!strcmp(argv[i], k)) return 1; return 0;
}

static float lr_at(int step, int total, float peak) {
    int warm = total / 20 + 1;
    if (step < warm) return peak * (float)(step + 1) / warm;
    float prog = (float)(step - warm) / (total - warm + 1);
    return 0.1f * peak + 0.9f * peak * 0.5f * (1.0f + cosf(3.14159265f * prog));
}

/* perda em dupla precisão (a CE do modelo retorna float; aqui precisamos de
 * resolução para a diferença finita) */
static double loss_dbl(TnModel *m, const int *toks, const int *targets, int T, int V) {
    const float *lg = tn_model_forward(m, toks, T);
    double loss = 0; int nval = 0;
    for (int t = 0; t < T; ++t) {
        if (targets[t] < 0) continue;
        const float *lr = lg + (size_t)t * V;
        float mx = lr[0]; for (int v = 1; v < V; ++v) if (lr[v] > mx) mx = lr[v];
        double sum = 0; for (int v = 0; v < V; ++v) sum += exp((double)lr[v] - mx);
        loss += (mx + log(sum)) - lr[targets[t]];
        nval++;
    }
    return loss / (nval ? nval : 1);
}

/* verificação numérica do backward (foca em gradientes resolvíveis em fp32) */
static void grad_check(TnModel *m, const int *toks, int T) {
    int V = tn_model_config(m).vocab;
    float *dl = (float *)tn_xmalloc(sizeof(float) * T * V);
    int *targets = (int *)tn_xmalloc(sizeof(int) * T);
    for (int t = 0; t < T; ++t) targets[t] = (t + 1 < T) ? toks[t + 1] : -1;

    tn_model_zero_grad(m);
    const float *lg = tn_model_forward(m, toks, T);
    tn_cross_entropy(lg, targets, T, V, dl);
    tn_model_backward(m, toks, T, dl);

    TnTensor *Ts; int nT = tn_model_tensors(m, &Ts);
    TnRng rng; tn_rng_seed(&rng, 7);
    double eps = 2e-3, worst = 0;
    int shown = 0, checked = 0, tries = 0;
    printf("== grad check (gradientes |g|>3e-3, fp64 nas diferencas) ==\n");
    while (checked < 20 && tries < 4000) {
        tries++;
        int ti = (int)(tn_rng_u64(&rng) % nT);
        int j = (int)(tn_rng_u64(&rng) % Ts[ti].n);
        float ana = Ts[ti].g[j];
        if (fabsf(ana) < 3e-3f) continue;   /* não resolvível em fp32 */
        float orig = Ts[ti].p[j];
        Ts[ti].p[j] = orig + (float)eps;
        double lp = loss_dbl(m, toks, targets, T, V);
        Ts[ti].p[j] = orig - (float)eps;
        double lm = loss_dbl(m, toks, targets, T, V);
        Ts[ti].p[j] = orig;
        double num = (lp - lm) / (2 * eps);
        double rel = fabs(num - ana) / (fabs(num) + fabs(ana) + 1e-9);
        if (rel > worst) worst = rel;
        checked++;
        if (shown++ < 10) printf("  %-7s[%6d] ana=% .5f num=% .5f rel=%.2e\n",
                                 Ts[ti].name, j, ana, num, rel);
    }
    printf("pior erro relativo (%d checados): %.3e  -> %s\n", checked, worst,
           worst < 2e-2 ? "OK: backward consistente" : "ATENCAO");
    free(dl); free(targets);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "uso: tiner-train <corpus.txt> [opcoes]\n"); return 1; }
    const char *corpus_path = argv[1];
    const char *out = opt_str(argc, argv, "--out", "model");
    int vocab_target = opt_int(argc, argv, "--vocab", 512);
    int steps = opt_int(argc, argv, "--steps", 2000);
    int seq = opt_int(argc, argv, "--seq", 64);
    int batch = opt_int(argc, argv, "--batch", 16);
    int microbatch = opt_int(argc, argv, "--microbatch", 0);
    int log_every = opt_int(argc, argv, "--log-every", 10);
    float lr = opt_f(argc, argv, "--lr", 3e-4f);
    int save_every = opt_int(argc, argv, "--save-every", 0);  /* checkpoint periódico */
    int no_save = has_flag(argc, argv, "--no-save");
    long max_bytes = (long)opt_int(argc, argv, "--max-bytes", 4 * 1024 * 1024);
    const char *size = opt_str(argc, argv, "--size", "nano");
    const char *tok_in = opt_str(argc, argv, "--tok", NULL);
    const char *init_prefix = opt_str(argc, argv, "--init", NULL);  /* continua de um checkpoint */
    const char *precision = opt_str(argc, argv, "--precision", "fp32");  /* fp32 | fp16 | fp16w */
    if (strcmp(precision, "int8") == 0) {
        fprintf(stderr, "tiner: INT8 nao serve para TREINO (gradientes tem faixa dinamica grande;\n"
                        "       int8 e tecnica de INFERENCIA). Use --precision fp32|fp16|fp16w para\n"
                        "       treino, e a quantizacao int8 na inferencia (tiner-infer). Abortando.\n");
        return 1;
    }
    /* fp16w: GEMM/pesos grandes fp16, gradientes fp32 e Adam8 (~8 B/param);
     * necessário p/ xl15 (~1.5B) em 16 GB. */
    int want_fp16w = (strcmp(precision, "fp16w") == 0);
    int want_fp16 = (strcmp(precision, "fp16") == 0) || want_fp16w;
    if (seq <= 0 || batch <= 0 || microbatch < 0 || steps <= 0 || log_every <= 0) {
        fprintf(stderr, "tiner: --seq/--batch/--steps/--log-every devem ser >0; --microbatch deve ser >=0\n");
        return 1;
    }

    /* --describe: calcula parâmetros e memória da config SEM alocar nada
     * (alocar 1B travaria a máquina) e sai. Útil para dimensionar o hardware. */
    if (has_flag(argc, argv, "--describe")) {
        int V = vocab_target;
        TnConfig cfg;
        if      (strcmp(size,"xl15") ==0) cfg = tn_config_xl15(V);
        else if (strcmp(size,"xl")   ==0) cfg = tn_config_xl(V);
        else if (strcmp(size,"large")==0) cfg = tn_config_large(V);
        else if (strcmp(size,"base") ==0) cfg = tn_config_base(V);
        else if (strcmp(size,"small")==0) cfg = tn_config_small(V);
        else if (strcmp(size,"tiny") ==0) cfg = tn_config_tiny(V);
        else                              cfg = tn_config_nano(V);
        long p = tn_config_num_params(cfg);
        /* fp16w: matrizes grandes (peso2+grad4+Adam8 ~8 B) e o resto fp32. */
        double train32 = p*16.0/1073741824.0;   /* fp32: peso+grad+Adam m+v (16 B) */
        double train8  = p*10.0/1073741824.0;   /* Adam 8-bit: peso4+grad4+m1+v1 (10 B) */
        double train16w= p* 8.0/1073741824.0;   /* fp16w: peso2+grad4+m1+v1 (8 B) */
        double infer_gb = p* 4.0/1073741824.0;   /* fp32: só pesos */
        printf("=== %s (vocab %d) ===\n", size, V);
        printf("  d_model=%d n_layers=%d n_heads=%d n_kv=%d d_ff=%d ctx=%d\n",
               cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff, cfg.max_seq);
        printf("  parametros: %ld  (%.1f M / %.3f B)\n", p, p/1e6, p/1e9);
        printf("  VRAM treino fp32   (16 B/param): %.2f GB  -> 6GB: %s | 16GB: %s\n",
               train32, train32<=6.0?"CABE":"NAO CABE", train32<=15.0?"CABE":"NAO CABE");
        printf("  VRAM treino Adam8  (10 B/param): %.2f GB  -> 6GB: %s | 16GB: %s\n",
               train8,  train8 <=6.0?"CABE":"NAO CABE", train8 <=15.0?"CABE":"NAO CABE");
        printf("  VRAM treino fp16w  ( 8 B/param): %.2f GB  -> 6GB: %s | 16GB: %s\n",
               train16w, train16w<=6.0?"CABE":"NAO CABE", train16w<=15.0?"CABE":"NAO CABE");
        printf("  (fora as ativacoes: ~L*seq*(5*d_model+3*d_ff)*4 B, escolha --seq)\n");
        printf("  VRAM inferencia fp32 (4 B/param): %.2f GB\n", infer_gb);
        printf("  RAM inferencia INT8  (1 B/param): %.2f GB\n", p*1.0/1073741824.0);
        return 0;
    }

    size_t len = 0;
    char *text = tn_read_file(corpus_path, &len);
    if (!text) { fprintf(stderr, "nao abriu corpus %s\n", corpus_path); return 1; }
    if ((long)len > max_bytes) len = max_bytes;
    printf("corpus: %s (%zu bytes usados)\n", corpus_path, len);

    /* tokenizador (com --init, vem do checkpoint) */
    char ipath[512];
    TnTokenizer *tok;
    if (init_prefix) {
        snprintf(ipath, sizeof ipath, "%s.tok", init_prefix);
        tok = tn_tok_load(ipath);
        if (!tok) { fprintf(stderr, "nao carregou tokenizador %s\n", ipath); return 1; }
        printf("warm start: tokenizador de %s (vocab=%d)\n", ipath, tn_tok_vocab_size(tok));
    } else if (tok_in) {
        tok = tn_tok_load(tok_in);
        if (!tok) { fprintf(stderr, "nao carregou tokenizador %s\n", tok_in); return 1; }
        printf("tokenizador carregado: vocab=%d\n", tn_tok_vocab_size(tok));
    } else {
        tok = tn_tok_create();
        printf("treinando BPE -> vocab alvo %d ...\n", vocab_target);
        tn_tok_train(tok, text, len, vocab_target);
        printf("tokenizador: vocab=%d\n", tn_tok_vocab_size(tok));
    }
    int V = tn_tok_vocab_size(tok);

    /* codifica corpus -> stream de tokens */
    int cap = (int)len + 16;
    int *stream = (int *)tn_xmalloc(sizeof(int) * cap);
    int n = tn_tok_encode(tok, text, len, stream, cap, 0, 0);
    free(text);
    printf("stream: %d tokens (%.2f bytes/token)\n", n, (double)len / n);
    if (n < seq + 2) { fprintf(stderr, "corpus muito curto\n"); return 1; }

    /* modelo: novo ou continuado de um checkpoint */
    TnModel *m;
    TnConfig cfg;
    if (init_prefix) {
        snprintf(ipath, sizeof ipath, "%s.tnm", init_prefix);
        m = tn_model_load(ipath);
        if (!m) { fprintf(stderr, "nao carregou modelo %s\n", ipath); return 1; }
        cfg = tn_model_config(m);
        if (cfg.vocab != V) { fprintf(stderr, "vocab do modelo (%d) != tokenizador (%d)\n", cfg.vocab, V); return 1; }
        printf("warm start: modelo de %s\n", ipath);
    } else {
        if      (strcmp(size, "xl15")  == 0) cfg = tn_config_xl15(V);
        else if (strcmp(size, "xl")    == 0) cfg = tn_config_xl(V);
        else if (strcmp(size, "large") == 0) cfg = tn_config_large(V);
        else if (strcmp(size, "base")  == 0) cfg = tn_config_base(V);
        else if (strcmp(size, "small") == 0) cfg = tn_config_small(V);
        else if (strcmp(size, "tiny")  == 0) cfg = tn_config_tiny(V);
        else                                 cfg = tn_config_nano(V);
        m = tn_model_create(cfg, 1234);
    }
    if (seq > cfg.max_seq) seq = cfg.max_seq;
    printf("modelo: d=%d L=%d H=%d ff=%d ctx=%d  params=%ld\n",
           cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.d_ff, cfg.max_seq,
           tn_model_num_params(m));

    if (has_flag(argc, argv, "--gradcheck")) {
        grad_check(m, stream, seq < n ? seq : n - 1);
        tn_model_free(m); tn_tok_free(tok); free(stream); return 0;
    }

    /* treino on-device se o backend tiver um motor (CUDA/ROCm); senão, CPU */
    TnTensor *Ts; int nT = tn_model_tensors(m, &Ts);
    tn_backend_set_fp16(want_fp16);          /* precisão do GEMM escolhida pelo usuário */
    tn_backend_set_fp16w(want_fp16w);        /* armazenamento fp16 de pesos+grads */
    tn_backend_set_microbatch(microbatch);   /* 0=auto: mira ~4096 tokens/chamada */
    TnConfig tcfg = cfg;                     /* arena do motor dimensionada pelo --seq */
    if (seq < tcfg.max_seq) tcfg.max_seq = seq;
    /* Com GPU disponível, libere o scratch de CPU e os grads de host ANTES de
     * alocar na VRAM: num modelo grande são vários GB de RAM que, retidos,
     * sufocam o backing de host que o driver (WDDM) usa p/ as alocações de GPU. */
    int freed_scratch = tn_backend_has_gpu();
    if (freed_scratch) tn_model_free_scratch(m);
    int gpu = tn_backend_train_begin(tcfg, Ts, nT);
    if (gpu) printf("treino on-device: motor %s, GEMM=%s%s (sem H2D/D2H por GEMM)\n",
                    tn_backend_name(), want_fp16 ? "fp16" : "fp32",
                    want_fp16w ? "+pesos fp16, grads fp32 (SR-Adam8)" : "");
    if (!gpu && freed_scratch) {
        fprintf(stderr, "tiner: GPU detectada mas o motor on-device falhou ao iniciar (VRAM?);\n"
                        "       o scratch de CPU ja foi liberado, entao nao ha fallback. Abortando.\n"
                        "       (backend: %s) Tente --seq menor ou --precision fp16w.\n",
                tn_backend_name());
        return 1;
    }
    if (!gpu && tn_config_num_params(cfg) > 200000000L) {
        fprintf(stderr, "tiner: modelo de %.2f B params SEM motor de GPU — treino na CPU seria\n"
                        "       inviavel (dias por epoca) e alocaria dezenas de GB de RAM. Abortando.\n"
                        "       (verifique o backend: %s)\n",
                tn_config_num_params(cfg)/1e9, tn_backend_name());
        return 1;
    }

    /* Os pesos já foram enviados ao device em train_begin e agora vivem na VRAM.
     * A cópia fp32 de host (~5,8 GB num 1.5B) só serve p/ salvar: libere-a e
     * rematerialize apenas nos checkpoints (aloca -> baixa -> grava -> libera). */
    if (gpu) tn_model_free_weights(m);

    TnAdam *opt = gpu ? NULL : tn_adam_create(m, 0.9f, 0.95f, 1e-8f, 0.01f);
    float *dl = gpu ? NULL : (float *)tn_xmalloc(sizeof(float) * seq * V);
    int *targets = (int *)tn_xmalloc(sizeof(int) * seq);
    int *btoks = gpu ? (int *)tn_xmalloc(sizeof(int) * batch * seq) : NULL;
    int *btgts = gpu ? (int *)tn_xmalloc(sizeof(int) * batch * seq) : NULL;
    TnRng rng; tn_rng_seed(&rng, 42);

    double train_t0 = wall_seconds(), report_t0 = train_t0;
    long long report_tokens = 0, total_tokens = 0;
    long nparams = tn_config_num_params(cfg);
    for (int step = 0; step < steps; ++step) {
        double step_t0 = wall_seconds();
        float cur_lr = lr_at(step, steps, lr), avg, gn = 0;
        if (gpu) {
            for (int b = 0; b < batch; ++b) {
                int start = (int)(tn_rng_u64(&rng) % (n - seq - 1));
                const int *win = stream + start;
                for (int t = 0; t < seq; ++t) { btoks[b*seq+t] = win[t]; btgts[b*seq+t] = win[t+1]; }
            }
            avg = tn_backend_train_step(btoks, btgts, batch, seq, cur_lr, 0.9f, 0.95f, 1e-8f, 0.01f, 1.0f, &gn);
        } else {
            tn_model_zero_grad(m);
            float bloss = 0;
            for (int b = 0; b < batch; ++b) {
                int start = (int)(tn_rng_u64(&rng) % (n - seq - 1));
                const int *win = stream + start;
                for (int t = 0; t < seq; ++t) targets[t] = win[t + 1];
                const float *lg = tn_model_forward(m, win, seq);
                bloss += tn_cross_entropy(lg, targets, seq, V, dl);
                for (int i = 0; i < seq * V; ++i) dl[i] /= batch;
                tn_model_backward(m, win, seq, dl);
            }
            gn = tn_adam_step(opt, m, cur_lr, 1.0f);
            avg = bloss / batch;
        }
        double step_s = wall_seconds() - step_t0;
        long long step_tokens = (long long)batch * seq;
        report_tokens += step_tokens; total_tokens += step_tokens;
        if (step % log_every == 0 || step == steps - 1) {
            double now = wall_seconds(), interval = now - report_t0, elapsed = now - train_t0;
            double toks = interval > 0 ? report_tokens / interval : 0.0;
            double avg_toks = elapsed > 0 ? total_tokens / elapsed : 0.0;
            double tflops = step_s > 0 ? (6.0 * (double)nparams * step_tokens / step_s) / 1e12 : 0.0;
            double eta_s = avg_toks > 0 ? ((double)(steps-step-1) * step_tokens) / avg_toks : 0.0;
            printf("passo %5d/%d  loss=%.4f  ppl=%.2f  lr=%.2e  |g|=%.2f"
                   "  %.2fs  %.0f tok/s  %.2f TF/s  ETA %.1fh\n",
                   step, steps, avg, expf(avg), cur_lr, gn,
                   step_s, toks, tflops, eta_s/3600.0);
            fflush(stdout);
            report_t0 = now; report_tokens = 0;
        }
        if (!no_save && save_every > 0 && step > 0 && step % save_every == 0) {
            char p[512];
            if (gpu) { tn_model_alloc_weights(m); tn_backend_train_sync(Ts, nT); }  /* device->host p */
            snprintf(p, sizeof p, "%s.tnm", out); tn_model_save(m, p);
            snprintf(p, sizeof p, "%s.tok", out); tn_tok_save(tok, p);
            if (gpu) tn_model_free_weights(m);                                      /* volta a RAM ~0 */
            printf("  [checkpoint salvo no passo %d]\n", step); fflush(stdout);
        }
    }
    if (!no_save) {
        if (gpu) { tn_model_alloc_weights(m); tn_backend_train_sync(Ts, nT); }  /* baixa os pesos p/ salvar */
        char path[512];
        snprintf(path, sizeof path, "%s.tnm", out);
        tn_model_save(m, path);
        snprintf(path, sizeof path, "%s.tok", out);
        tn_tok_save(tok, path);
        printf("salvo: %s.tnm  %s.tok\n", out, out);
    } else {
        printf("benchmark concluido (--no-save)\n");
    }

    if (gpu) tn_backend_train_end();
    free(dl); free(targets); free(btoks); free(btgts); free(stream);
    tn_adam_free(opt); tn_model_free(m); tn_tok_free(tok);
    return 0;
}
