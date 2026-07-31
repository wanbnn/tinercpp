/* tiner-infer — geração autoregressiva (predição do próximo token).
 *
 * Uso:
 *   tiner-infer <prefix> [--prompt "texto"] [--n 200]
 *               [--temp 0.9] [--topk 40] [--topp 0.95] [--rep 1.1] [--seed 0]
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
/* argv no Windows vem na codepage ANSI (cp1252); o modelo treina em UTF-8.
 * Converte cp1252 -> UTF-8 para o prompt casar com o vocabulário do modelo. */
static const char *to_utf8(const char *s) {
    int wn = MultiByteToWideChar(CP_ACP, 0, s, -1, NULL, 0);
    if (wn <= 0) return s;
    wchar_t *w = (wchar_t *)malloc(sizeof(wchar_t) * wn);
    MultiByteToWideChar(CP_ACP, 0, s, -1, w, wn);
    int un = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
    char *u = (char *)malloc(un);
    WideCharToMultiByte(CP_UTF8, 0, w, -1, u, un, NULL, NULL);
    free(w);
    return u;
}
#else
static const char *to_utf8(const char *s) { return s; }
#endif

static const char *opt_str(int c, char **v, const char *k, const char *d) {
    for (int i = 1; i < c - 1; ++i) if (!strcmp(v[i], k)) return v[i + 1]; return d;
}
static int   opt_int(int c, char **v, const char *k, int d) {
    const char *s = opt_str(c, v, k, NULL); return s ? atoi(s) : d; }
static float opt_f(int c, char **v, const char *k, float d) {
    const char *s = opt_str(c, v, k, NULL); return s ? (float)atof(s) : d; }

int main(int argc, char **argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);   /* exibe os acentos UTF-8 corretamente no console */
#endif
    if (argc < 2) { fprintf(stderr, "uso: tiner-infer <prefix> [--prompt ...] [--chat]\n"); return 1; }
    const char *prefix = argv[1];
    const char *prompt = to_utf8(opt_str(argc, argv, "--prompt", ""));
    int n_gen = opt_int(argc, argv, "--n", 200);
    /* seed ALEATÓRIA por padrão (varia a cada execução); --seed fixa p/ reproduzir */
    uint64_t seed = (uint64_t)opt_int(argc, argv, "--seed", 0);
    if (seed == 0) {
        seed = (uint64_t)time(NULL) * 2654435761u ^ (uint64_t)(uintptr_t)&prefix;
#ifdef _WIN32
        LARGE_INTEGER qpc; QueryPerformanceCounter(&qpc);   /* alta resolução: muda a cada µs */
        seed ^= (uint64_t)qpc.QuadPart * 0x9E3779B97F4A7C15ULL;
#else
        seed ^= (uint64_t)clock() * 0x9E3779B97F4A7C15ULL;
#endif
    }

    TnSampleCfg sc = tn_sample_default();
    sc.temperature = opt_f(argc, argv, "--temp", sc.temperature);
    sc.top_k       = opt_int(argc, argv, "--topk", sc.top_k);
    sc.top_p       = opt_f(argc, argv, "--topp", sc.top_p);
    sc.rep_penalty = opt_f(argc, argv, "--rep", sc.rep_penalty);

    char path[512];
    snprintf(path, sizeof path, "%s.tnm", prefix);
    TnModel *m = tn_model_load(path);
    if (!m) { fprintf(stderr, "nao carregou modelo %s\n", path); return 1; }
    snprintf(path, sizeof path, "%s.tok", prefix);
    TnTokenizer *tok = tn_tok_load(path);
    if (!tok) { fprintf(stderr, "nao carregou tokenizador %s\n", path); return 1; }

    /* --quant int8: quantiza os pesos pesados para int8 (4x menos memória) */
    const char *quant = opt_str(argc, argv, "--quant", NULL);
    if (quant && !strcmp(quant, "int8")) {
        long long before = tn_model_param_bytes(m);
        tn_model_quantize_int8(m);
        long long after = tn_model_param_bytes(m);
        fprintf(stderr, "[quant int8: params %.1f MB -> %.1f MB (%.1fx)]\n",
                before/1048576.0, after/1048576.0, (double)before/after);
    }

    TnConfig cfg = tn_model_config(m);
    fprintf(stderr, "[backend=%s vocab=%d ctx=%d params=%ld]\n",
            tn_backend_name(), cfg.vocab, cfg.max_seq, tn_model_num_params(m));

    /* modo conversa. Dois caminhos:
     *  - v2 (tokenizador com chat tokens): alimenta "<|user|>texto<|assistant|>"
     *    e gera até <|eot|> (parada limpa). Marcadores são ids atômicos.
     *  - legado: alimenta só "Usuário: <texto>" e espera o modelo gerar
     *    "\nAssistente: <resposta>" (extraída por texto). */
    int chat = 0;
    for (int i = 1; i < argc; ++i) if (!strcmp(argv[i], "--chat")) chat = 1;
    int nspec = tn_tok_n_special(tok);
    int v2chat = chat && nspec > TN_N_SPECIAL_V1;   /* tem chat tokens (>=7) */
    int v3chat = chat && nspec >= TN_N_SPECIAL;     /* tem <|system|> (8): ChatML */
    /* system prompt deve casar com o do treino (tools/build_sharegpt.py) */
    const char *SYS = opt_str(argc, argv, "--system",
        "Você é o tiner, um assistente prestativo que responde em português de forma clara.");
    char chatbuf[4096];
    const char *enc_prompt = prompt;
    if (v3chat) {        /* ChatML: system + <|eot|> após cada turno */
        snprintf(chatbuf, sizeof chatbuf,
                 "<|system|>%s<|eot|><|user|>%s<|eot|><|assistant|>", SYS, prompt);
        enc_prompt = chatbuf;
    } else if (v2chat) { /* v2: sem system, sem eot após user */
        snprintf(chatbuf, sizeof chatbuf, "<|user|>%s<|assistant|>", prompt);
        enc_prompt = chatbuf;
    } else if (chat) {   /* legado texto */
        snprintf(chatbuf, sizeof chatbuf, "Usuário: %s", prompt);
        enc_prompt = chatbuf;
    }

    int S = cfg.max_seq;
    int cap = S + n_gen + 8;
    int *ids = (int *)tn_xmalloc(sizeof(int) * cap);
    /* sem BOS: o pré-treino codifica o corpus sem BOS/EOS — manter consistente */
    int len = tn_tok_encode(tok, enc_prompt, strlen(enc_prompt), ids, cap, 0, 0);

    TnRng rng; tn_rng_seed(&rng, seed);
    char buf[8192];
    TnKVCache *kv = tn_kv_create(m);

    /* prefill incremental do prompt (mantém só os últimos S tokens) */
    int pos = 0;
    const float *logits = NULL;
    for (int i = (len > S ? len - S : 0); i < len; ++i)
        logits = tn_model_decode_step(m, kv, ids[i], pos++);

    int no_echo = chat;   /* chat nunca ecoa o template */
    for (int i = 1; i < argc; ++i) if (!strcmp(argv[i], "--no-echo")) no_echo = 1;
    if (!no_echo) { printf("%s", prompt); fflush(stdout); }

    /* modo chat: acumula a geração mas TRANSMITE a resposta token a token, ao vivo */
    char gen[8192]; int glen = 0, printed = 0, started = 0; gen[0] = '\0';
    int stop = 0;
    for (int g = 0; g < n_gen && len < cap - 1 && !stop; ++g) {
        int rec_n = len < 32 ? len : 32;
        int nxt = tn_sample(logits, cfg.vocab, &sc, ids + (len - rec_n), rec_n, &rng);
        if (nxt == TN_EOS) break;
        if (v2chat && (nxt == TN_EOT || nxt == TN_USR)) break;   /* fim do turno */
        ids[len++] = nxt;
        int w = tn_tok_decode(tok, &nxt, 1, buf, sizeof buf);
        if (v2chat) {
            fwrite(buf, 1, w, stdout); fflush(stdout);   /* specials -> vazio */
        } else if (chat) {
            for (int j = 0; j < w && glen < (int)sizeof(gen) - 1; ++j) gen[glen++] = buf[j];
            gen[glen] = '\0';
            if (!started) {   /* espera o modelo emitir "Assistente:" */
                char *a = strstr(gen, "Assistente:");
                if (a) { char *r = a + 11; while (*r == ' ' || *r == ':') r++; printed = (int)(r - gen); started = 1; }
            }
            if (started) {    /* imprime os novos bytes da resposta, parando na quebra de linha */
                while (printed < glen) {
                    char c = gen[printed];
                    if (c == '\n') { stop = 1; break; }
                    putchar(c); printed++;
                }
                fflush(stdout);
            }
            if (!stop && strstr(gen, "\nUsuário")) stop = 1;
        } else {
            fwrite(buf, 1, w, stdout); fflush(stdout);
        }

        if (pos >= S) {                         /* janela cheia: desliza e re-prefilla */
            int keep = S - 1, start = len - keep;
            tn_kv_reset(kv); pos = 0;
            for (int i = start; i < len; ++i) logits = tn_model_decode_step(m, kv, ids[i], pos++);
        } else {
            logits = tn_model_decode_step(m, kv, nxt, pos++);
        }
    }
    printf("\n");

    tn_kv_free(kv);
    free(ids); tn_model_free(m); tn_tok_free(tok);
    return 0;
}
