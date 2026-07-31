/* tiner-chat — REPL de conversa interativo (estilo llama-cli chat).
 *
 * Carrega o modelo UMA vez e mantém a conversa no KV-cache entre turnos, então
 * dá para conversar sem reinvocar o programa. Para no <|eot|> (turno limpo).
 *
 * Uso:
 *   tiner-chat <prefixo> [opcoes]
 *     -t N            usa N threads de CPU (padrao: TODOS os nucleos)
 *     -gpu            usa a GPU (so no binario CUDA; senao avisa)
 *     --temp X        temperatura            [0.7]
 *     --topk N        top-k                  [40]
 *     --topp X        top-p                  [0.95]
 *     --rep X         penalidade de repeticao[1.1]
 *     --system "..."  prompt de sistema (persona)
 *     --seed N        semente (0 = aleatoria)
 *     -n N            max de tokens por resposta [256]
 *   Comandos no chat: /sair  /reset  /system <txt>  /ajuda
 */
#include "tiner/model.h"
#include "tiner/tokenizer.h"
#include "tiner/sample.h"
#include "tiner/backend.h"
#include "tiner/util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>
#ifdef _WIN32
#include <windows.h>
#endif

static const char *opt_str(int c, char **v, const char *k, const char *d) {
    for (int i = 1; i < c - 1; ++i) if (!strcmp(v[i], k)) return v[i + 1]; return d; }
static int   opt_int(int c, char **v, const char *k, int d) {
    const char *s = opt_str(c, v, k, NULL); return s ? atoi(s) : d; }
static float opt_f(int c, char **v, const char *k, float d) {
    const char *s = opt_str(c, v, k, NULL); return s ? (float)atof(s) : d; }
static int   has_flag(int c, char **v, const char *k) {
    for (int i = 1; i < c; ++i) if (!strcmp(v[i], k)) return 1; return 0; }

/* lê uma linha do usuário em UTF-8 (no console do Windows usa ReadConsoleW p/
 * pegar acentos corretamente; em pipe/arquivo lê bytes como UTF-8). */
static int read_line(char *buf, int cap) {
#ifdef _WIN32
    HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode;
    if (GetConsoleMode(h, &mode)) {
        wchar_t w[8192]; DWORD nr = 0;
        if (!ReadConsoleW(h, w, 8191, &nr, NULL) || nr == 0) return 0;
        w[nr] = 0;
        WideCharToMultiByte(CP_UTF8, 0, w, -1, buf, cap, NULL, NULL);
        size_t n = strlen(buf);
        while (n && (buf[n-1] == '\n' || buf[n-1] == '\r')) buf[--n] = 0;
        return 1;
    }
#endif
    if (!fgets(buf, cap, stdin)) return 0;
    size_t n = strlen(buf);
    while (n && (buf[n-1] == '\n' || buf[n-1] == '\r')) buf[--n] = 0;
    return 1;
}

/* estado da conversa: janela de tokens no KV-cache */
typedef struct {
    TnModel *m; TnKVCache *kv; int *ids; int plen, pos, S, cap;
} Ctx;

/* alimenta um token no KV (posição corrente); desliza a janela quando enche,
 * reconstruindo o cache a partir dos últimos ~3/4 de S (custo amortizado). */
static const float *feed(Ctx *c, int tok) {
    if (c->plen >= c->cap) {                 /* compacta o buffer (raro) */
        int keep = c->S;
        memmove(c->ids, c->ids + c->plen - keep, keep * sizeof(int));
        c->plen = keep; c->pos = c->S;       /* força reconstrução abaixo */
    }
    c->ids[c->plen++] = tok;
    if (c->pos < c->S)
        return tn_model_decode_step(c->m, c->kv, tok, c->pos++);
    /* janela cheia: reconstrói o KV com os últimos `keep` tokens */
    int keep = c->S - c->S / 4; if (keep > c->plen) keep = c->plen;
    tn_kv_reset(c->kv); c->pos = 0;
    const float *lg = NULL;
    for (int i = c->plen - keep; i < c->plen; ++i)
        lg = tn_model_decode_step(c->m, c->kv, c->ids[i], c->pos++);
    return lg;
}

/* alimenta uma STRING (codifica e injeta cada token); retorna últimos logits */
static const float *feed_text(Ctx *c, TnTokenizer *tok, const char *s) {
    int cap = (int)strlen(s) + 8;
    int *tmp = (int *)tn_xmalloc(sizeof(int) * cap);
    int n = tn_tok_encode(tok, s, strlen(s), tmp, cap, 0, 0);
    const float *lg = NULL;
    for (int i = 0; i < n; ++i) lg = feed(c, tmp[i]);
    free(tmp);
    return lg;
}

int main(int argc, char **argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    if (argc < 2 || argv[1][0] == '-') {
        fprintf(stderr, "uso: tiner-chat <prefixo> [-t N] [-gpu] [--temp X] [--topk N]\n"
                        "                 [--system \"...\"] [-n N]\n");
        return 1;
    }
    const char *prefix = argv[1];
    int want_gpu = has_flag(argc, argv, "-gpu");
    int threads  = opt_int(argc, argv, "-t", 0);     /* 0 = todos */
    int n_gen    = opt_int(argc, argv, "-n", 256);
    uint64_t seed = (uint64_t)opt_int(argc, argv, "--seed", 0);
    if (seed == 0) {
        seed = (uint64_t)time(NULL) * 2654435761u ^ (uint64_t)(uintptr_t)&prefix;
#ifdef _WIN32
        LARGE_INTEGER q; QueryPerformanceCounter(&q); seed ^= (uint64_t)q.QuadPart * 0x9E3779B97F4A7C15ULL;
#endif
    }
    char sysbuf[1024];
    snprintf(sysbuf, sizeof sysbuf, "%s", opt_str(argc, argv, "--system",
        "Você é o tiner, um assistente prestativo que responde em português de forma clara."));

    TnSampleCfg sc = tn_sample_default();
    sc.temperature = opt_f(argc, argv, "--temp", 0.7f);
    sc.top_k       = opt_int(argc, argv, "--topk", 40);
    sc.top_p       = opt_f(argc, argv, "--topp", 0.95f);
    sc.rep_penalty = opt_f(argc, argv, "--rep", 1.1f);

    /* backend: padrão CPU com TODAS as threads; -gpu liga a GPU se houver */
    tn_backend_set_threads(threads);
    if (want_gpu) {
        if (tn_backend_has_gpu()) tn_backend_set_gpu(1);
        else fprintf(stderr, "[aviso: este binário não tem GPU; rode build-cuda/Release/tiner-chat para -gpu. Seguindo em CPU.]\n");
    } else {
        tn_backend_set_gpu(0);
    }

    char path[512];
    snprintf(path, sizeof path, "%s.tnm", prefix);
    TnModel *m = tn_model_load(path);
    if (!m) { fprintf(stderr, "nao carregou modelo %s\n", path); return 1; }
    snprintf(path, sizeof path, "%s.tok", prefix);
    TnTokenizer *tok = tn_tok_load(path);
    if (!tok) { fprintf(stderr, "nao carregou tokenizador %s\n", path); return 1; }

    TnConfig cfg = tn_model_config(m);
    int nspec = tn_tok_n_special(tok);
    int v3 = nspec >= TN_N_SPECIAL;          /* tem <|system|> (ChatML)      */
    int v2 = nspec > TN_N_SPECIAL_V1;        /* tem <|user|>/<|assistant|>   */

    fprintf(stderr, "tiner-chat | %s | params=%ld vocab=%d ctx=%d | backend=%s | threads=%d\n",
            prefix, tn_model_num_params(m), cfg.vocab, cfg.max_seq,
            tn_backend_name(), tn_backend_get_threads());
    fprintf(stderr, "formato=%s | comandos: /sair  /reset  /system <txt>  /ajuda\n\n",
            v3 ? "ChatML(system)" : v2 ? "chat-tokens" : "texto-legado");

    Ctx c; c.m = m; c.kv = tn_kv_create(m); c.S = cfg.max_seq;
    c.cap = 32 * c.S + n_gen + 64;
    c.ids = (int *)tn_xmalloc(sizeof(int) * c.cap);
    c.plen = 0; c.pos = 0;

    TnRng rng; tn_rng_seed(&rng, seed);
    char buf[8192], line[8192], turn[8300];

    /* prefilla o system prompt (ChatML) */
    if (v3) { snprintf(turn, sizeof turn, "<|system|>%s<|eot|>", sysbuf); feed_text(&c, tok, turn); }

    for (;;) {
        fprintf(stderr, "você> ");  fflush(stderr);
        if (!read_line(line, sizeof line)) break;
        if (line[0] == '\0') continue;
        if (!strcmp(line, "/sair") || !strcmp(line, "/quit") || !strcmp(line, "/exit")) break;
        if (!strcmp(line, "/ajuda") || !strcmp(line, "/help")) {
            fprintf(stderr, "  /sair  encerra | /reset  limpa o contexto | /system <txt>  muda a persona\n");
            continue;
        }
        if (!strcmp(line, "/reset") || !strcmp(line, "/clear")) {
            tn_kv_reset(c.kv); c.plen = 0; c.pos = 0;
            if (v3) { snprintf(turn, sizeof turn, "<|system|>%s<|eot|>", sysbuf); feed_text(&c, tok, turn); }
            fprintf(stderr, "[contexto limpo]\n");
            continue;
        }
        if (!strncmp(line, "/system ", 8)) {
            snprintf(sysbuf, sizeof sysbuf, "%s", line + 8);
            tn_kv_reset(c.kv); c.plen = 0; c.pos = 0;
            if (v3) { snprintf(turn, sizeof turn, "<|system|>%s<|eot|>", sysbuf); feed_text(&c, tok, turn); }
            fprintf(stderr, "[persona atualizada; contexto limpo]\n");
            continue;
        }

        /* abre o turno do usuário + marcador do assistente */
        if (v3)      snprintf(turn, sizeof turn, "<|user|>%s<|eot|><|assistant|>", line);
        else if (v2) snprintf(turn, sizeof turn, "<|user|>%s<|assistant|>", line);
        else         snprintf(turn, sizeof turn, "Usuário: %s\nAssistente:", line);
        const float *logits = feed_text(&c, tok, turn);

        fprintf(stderr, "tiner> "); fflush(stderr);
        int seen = 0;   /* pula espaço/quebra-de-linha à esquerda da resposta */
        for (int g = 0; g < n_gen; ++g) {
            int rec = c.plen < 32 ? c.plen : 32;
            int nxt = tn_sample(logits, cfg.vocab, &sc, c.ids + (c.plen - rec), rec, &rng);
            if (nxt == TN_EOS) break;
            if (v2 && (nxt == TN_EOT || nxt == TN_USR || nxt == TN_SYS)) break;
            int w = tn_tok_decode(tok, &nxt, 1, buf, sizeof buf);
            int stop = 0;
            for (int j = 0; j < w; ++j) {
                char ch = buf[j];
                if (!v2 && ch == '\n') { stop = 1; break; }   /* legado para no \n */
                if (!seen && (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t')) continue;
                seen = 1; putchar(ch);
            }
            fflush(stdout);
            if (stop) break;
            logits = feed(&c, nxt);
        }
        if (v2) feed(&c, TN_EOT);   /* fecha o turno no contexto */
        printf("\n");
    }

    fprintf(stderr, "\ntchau!\n");
    tn_kv_free(c.kv); free(c.ids);
    tn_model_free(m); tn_tok_free(tok);
    return 0;
}
