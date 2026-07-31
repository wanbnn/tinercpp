/* probe — visualiza a predição do próximo token (teacher forcing).
 * Codifica a frase inteira e, em cada posição t, mostra a probabilidade que o
 * modelo atribui ao próximo token REAL (ids[t+1]) e seu top-1 previsto. Como
 * usa os tokens da própria frase, não há ambiguidade de fronteira de BPE.
 * Uso: probe <prefix> "frase"
 */
#include "tiner/model.h"
#include "tiner/tokenizer.h"
#include "tiner/util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static void esc(const char *s, int w, char *out) {
    int d = 0;
    for (int i = 0; i < w && d < 60; ++i) {
        if (s[i] == '\n') { out[d++] = '\\'; out[d++] = 'n'; } else out[d++] = s[i];
    }
    out[d] = '\0';
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "uso: probe <prefix> \"frase\"\n"); return 1; }
    char path[512];
    snprintf(path, sizeof path, "%s.tnm", argv[1]); TnModel *m = tn_model_load(path);
    snprintf(path, sizeof path, "%s.tok", argv[1]); TnTokenizer *tok = tn_tok_load(path);
    if (!m || !tok) { fprintf(stderr, "nao carregou\n"); return 1; }
    int V = tn_model_config(m).vocab;

    /* argv[2] = texto, ou "@arquivo" para ler bytes exatos de um arquivo */
    const char *text = argv[2]; char *filebuf = NULL;
    if (argv[2][0] == '@') { size_t fl; filebuf = tn_read_file(argv[2] + 1, &fl); text = filebuf ? filebuf : ""; }
    int ids[1024];
    int n = tn_tok_encode(tok, text, strlen(text), ids, 1024, 0, 0);
    const float *logits = tn_model_forward(m, ids, n);

    printf("frase: \"%s\"  (%d tokens)\n", argv[2], n);
    printf("predição do PRÓXIMO token a cada posição (dado o prefixo real):\n");
    printf("  %-22s -> %-14s | token real e sua prob/rank\n", "...contexto (ult. tok)", "previsto (p)");
    char b1[64], b2[64], b3[64], e1[128], e2[128], e3[128];
    double conf = 0; int counted = 0;
    for (int t = 0; t < n - 1; ++t) {
        const float *lr = logits + (size_t)t * V;
        float mx = lr[0]; for (int v = 1; v < V; ++v) if (lr[v] > mx) mx = lr[v];
        double sum = 0; for (int v = 0; v < V; ++v) sum += expf(lr[v] - mx);
        int actual = ids[t + 1];
        float pa = expf(lr[actual] - mx) / sum;
        int best = 0; for (int v = 1; v < V; ++v) if (lr[v] > lr[best]) best = v;
        int rank = 1; for (int v = 0; v < V; ++v) if (lr[v] > lr[actual]) rank++;
        float pb = expf(lr[best] - mx) / sum;
        conf += pa; counted++;
        if (t < 3 || t >= n - 9) {   /* mostra início e fim */
            int w1 = tn_tok_decode(tok, &ids[t], 1, b1, 64); esc(b1, w1, e1);
            int w2 = tn_tok_decode(tok, &best, 1, b2, 64);   esc(b2, w2, e2);
            int w3 = tn_tok_decode(tok, &actual, 1, b3, 64); esc(b3, w3, e3);
            printf("  %-22s -> %-14s | real \"%s\" p=%.2f (rank %d)\n",
                   e1, e2, e3, pa, rank);
        } else if (t == 3) printf("  ...\n");
    }
    printf("confiança média no token correto: %.1f%%  (1.0=copia perfeita, <1.0=distribuição aprendida)\n",
           100.0 * conf / (counted ? counted : 1));
    tn_model_free(m); tn_tok_free(tok);
    return 0;
}
