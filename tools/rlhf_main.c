/* tiner-rlhf — alinhamento por preferência (DPO) e SFT leve.
 *
 * Uso:
 *   tiner-rlhf dpo <prefix-in> <prefix-out> <prefs.txt> [--steps 300] [--beta 0.1] [--lr 1e-5] [--batch 4]
 *   tiner-rlhf sft <prefix-in> <prefix-out> <corpus.txt> [--steps 1000] [--lr 1e-4] [--batch 8] [--seq 64]
 *
 * Formato de prefs.txt (blocos separados por linhas marcadoras):
 *   === PROMPT ===
 *   <texto do prompt>
 *   === CHOSEN ===
 *   <resposta preferida>
 *   === REJECTED ===
 *   <resposta rejeitada>
 *   (repete)
 */
#include "tiner/model.h"
#include "tiner/tokenizer.h"
#include "tiner/optim.h"
#include "tiner/rlhf.h"
#include "tiner/util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static const char *opt_str(int c, char **v, const char *k, const char *d) {
    for (int i = 1; i < c - 1; ++i) if (!strcmp(v[i], k)) return v[i + 1]; return d; }
static int   opt_int(int c, char **v, const char *k, int d) {
    const char *s = opt_str(c, v, k, NULL); return s ? atoi(s) : d; }
static float opt_f(int c, char **v, const char *k, float d) {
    const char *s = opt_str(c, v, k, NULL); return s ? (float)atof(s) : d; }

typedef struct { int *chosen, chosen_len, *rejected, rejected_len; } Pair;

/* encoda prompt+resp em ids (BOS ... EOS), truncado a max_seq */
static int *encode_join(TnTokenizer *tok, const char *a, const char *b, int max_seq, int *out_len) {
    size_t la = strlen(a), lb = strlen(b);
    char *joined = (char *)tn_xmalloc(la + lb + 2);
    memcpy(joined, a, la); joined[la] = '\n'; memcpy(joined + la + 1, b, lb); joined[la + 1 + lb] = '\0';
    int cap = (int)(la + lb) + 8;
    int *ids = (int *)tn_xmalloc(sizeof(int) * cap);
    int n = tn_tok_encode(tok, joined, la + 1 + lb, ids, cap, 1, 1);
    if (n > max_seq) n = max_seq;
    free(joined);
    *out_len = n; return ids;
}

static int load_prefs(const char *path, TnTokenizer *tok, int max_seq, Pair **out) {
    size_t len = 0; char *txt = tn_read_file(path, &len);
    if (!txt) return -1;
    Pair *pairs = NULL; int np = 0, cap = 0;
    char prompt[4096] = "", chosen[8192] = "", rejected[8192] = "";
    int section = -1;  /* 0=prompt 1=chosen 2=rejected */

    char *line = strtok(txt, "\n");
    while (1) {
        int flush = (line == NULL);
        if (!flush && strstr(line, "=== PROMPT ===")) {
            /* fecha o bloco anterior */
            if (prompt[0] && chosen[0] && rejected[0]) flush = 1; else { section = 0; prompt[0]=chosen[0]=rejected[0]='\0'; line = strtok(NULL, "\n"); continue; }
        }
        if (flush) {
            if (prompt[0] && chosen[0] && rejected[0]) {
                if (np == cap) { cap = cap ? cap * 2 : 16; pairs = (Pair *)realloc(pairs, sizeof(Pair) * cap); }
                pairs[np].chosen   = encode_join(tok, prompt, chosen,   max_seq, &pairs[np].chosen_len);
                pairs[np].rejected = encode_join(tok, prompt, rejected, max_seq, &pairs[np].rejected_len);
                np++;
            }
            prompt[0] = chosen[0] = rejected[0] = '\0'; section = 0;
            if (line == NULL) break;
            line = strtok(NULL, "\n"); continue;
        }
        if (strstr(line, "=== CHOSEN ===")) { section = 1; line = strtok(NULL, "\n"); continue; }
        if (strstr(line, "=== REJECTED ===")) { section = 2; line = strtok(NULL, "\n"); continue; }
        char *dst = section == 0 ? prompt : section == 1 ? chosen : rejected;
        if (dst) { size_t cl = strlen(dst); snprintf(dst + cl, (section==0?4096:8192) - cl, "%s%s", cl?"\n":"", line); }
        line = strtok(NULL, "\n");
    }
    free(txt);
    *out = pairs; return np;
}

static int run_dpo(int argc, char **argv) {
    const char *pin = argv[2], *pout = argv[3], *prefs = argv[4];
    int steps = opt_int(argc, argv, "--steps", 300);
    float beta = opt_f(argc, argv, "--beta", 0.1f);
    float lr = opt_f(argc, argv, "--lr", 1e-5f);
    int batch = opt_int(argc, argv, "--batch", 4);

    char path[512];
    snprintf(path, sizeof path, "%s.tnm", pin);
    TnModel *m = tn_model_load(path); if (!m) { fprintf(stderr, "modelo?\n"); return 1; }
    snprintf(path, sizeof path, "%s.tok", pin);
    TnTokenizer *tok = tn_tok_load(path); if (!tok) { fprintf(stderr, "tok?\n"); return 1; }
    TnConfig cfg = tn_model_config(m);

    Pair *pairs; int np = load_prefs(prefs, tok, cfg.max_seq, &pairs);
    if (np <= 0) { fprintf(stderr, "sem pares de preferencia em %s\n", prefs); return 1; }
    printf("DPO: %d pares  beta=%.2f lr=%.1e\n", np, beta, lr);

    TnModel *ref = tn_model_clone(m);   /* referência congelada */
    TnAdam *opt = tn_adam_create(m, 0.9f, 0.95f, 1e-8f, 0.0f);
    TnRng rng; tn_rng_seed(&rng, 99);

    for (int step = 0; step < steps; ++step) {
        tn_model_zero_grad(m);
        float bl = 0; int acc = 0;
        for (int b = 0; b < batch; ++b) {
            int i = (int)(tn_rng_u64(&rng) % np);
            TnPrefPair pp = { pairs[i].chosen, pairs[i].chosen_len,
                              pairs[i].rejected, pairs[i].rejected_len };
            int a; bl += tn_dpo_step(m, ref, &pp, beta, &a); acc += a;
        }
        /* média do batch nos gradientes */
        TnTensor *Ts; int nT = tn_model_tensors(m, &Ts);
        for (int i = 0; i < nT; ++i) for (int j = 0; j < Ts[i].n; ++j) Ts[i].g[j] /= batch;
        tn_adam_step(opt, m, lr, 1.0f);
        if (step % 20 == 0 || step == steps - 1)
            printf("passo %4d/%d  loss=%.4f  acc=%.0f%%\n",
                   step, steps, bl / batch, 100.0 * acc / batch);
    }

    snprintf(path, sizeof path, "%s.tnm", pout); tn_model_save(m, path);
    snprintf(path, sizeof path, "%s.tok", pout); tn_tok_save(tok, path);
    printf("alinhado salvo em %s.tnm / %s.tok\n", pout, pout);

    for (int i = 0; i < np; ++i) { free(pairs[i].chosen); free(pairs[i].rejected); }
    free(pairs);
    tn_adam_free(opt); tn_model_free(ref); tn_model_free(m); tn_tok_free(tok);
    return 0;
}

static int run_sft(int argc, char **argv) {
    const char *pin = argv[2], *pout = argv[3], *corpus = argv[4];
    int steps = opt_int(argc, argv, "--steps", 1000);
    float lr = opt_f(argc, argv, "--lr", 1e-4f);
    int batch = opt_int(argc, argv, "--batch", 8);
    int seq = opt_int(argc, argv, "--seq", 64);

    char path[512];
    snprintf(path, sizeof path, "%s.tnm", pin);
    TnModel *m = tn_model_load(path); if (!m) { fprintf(stderr, "modelo?\n"); return 1; }
    snprintf(path, sizeof path, "%s.tok", pin);
    TnTokenizer *tok = tn_tok_load(path); if (!tok) { fprintf(stderr, "tok?\n"); return 1; }
    TnConfig cfg = tn_model_config(m);
    int V = cfg.vocab; if (seq > cfg.max_seq) seq = cfg.max_seq;

    size_t len = 0; char *text = tn_read_file(corpus, &len);
    if (!text) { fprintf(stderr, "corpus?\n"); return 1; }
    int cap = (int)len + 16; int *stream = (int *)tn_xmalloc(sizeof(int) * cap);
    int n = tn_tok_encode(tok, text, len, stream, cap, 0, 0); free(text);
    if (n < seq + 2) { fprintf(stderr, "corpus curto\n"); return 1; }
    printf("SFT: %d tokens  lr=%.1e\n", n, lr);

    TnAdam *opt = tn_adam_create(m, 0.9f, 0.95f, 1e-8f, 0.01f);
    float *dl = (float *)tn_xmalloc(sizeof(float) * seq * V);
    int *tg = (int *)tn_xmalloc(sizeof(int) * seq);
    TnRng rng; tn_rng_seed(&rng, 7);

    for (int step = 0; step < steps; ++step) {
        tn_model_zero_grad(m); float bl = 0;
        for (int b = 0; b < batch; ++b) {
            int st = (int)(tn_rng_u64(&rng) % (n - seq - 1));
            const int *win = stream + st;
            for (int t = 0; t < seq; ++t) tg[t] = win[t + 1];
            bl += tn_cross_entropy(tn_model_forward(m, win, seq), tg, seq, V, dl);
            for (int i = 0; i < seq * V; ++i) dl[i] /= batch;
            tn_model_backward(m, win, seq, dl);
        }
        tn_adam_step(opt, m, lr, 1.0f);
        if (step % 50 == 0 || step == steps - 1)
            printf("passo %4d/%d  loss=%.4f\n", step, steps, bl / batch);
    }
    snprintf(path, sizeof path, "%s.tnm", pout); tn_model_save(m, path);
    snprintf(path, sizeof path, "%s.tok", pout); tn_tok_save(tok, path);
    printf("SFT salvo em %s.tnm / %s.tok\n", pout, pout);

    free(dl); free(tg); free(stream);
    tn_adam_free(opt); tn_model_free(m); tn_tok_free(tok);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr,
            "uso:\n"
            "  tiner-rlhf dpo <in> <out> <prefs.txt> [--steps --beta --lr --batch]\n"
            "  tiner-rlhf sft <in> <out> <corpus.txt> [--steps --lr --batch --seq]\n");
        return 1;
    }
    if (!strcmp(argv[1], "dpo")) return run_dpo(argc, argv);
    if (!strcmp(argv[1], "sft")) return run_sft(argc, argv);
    fprintf(stderr, "modo desconhecido: %s\n", argv[1]);
    return 1;
}
