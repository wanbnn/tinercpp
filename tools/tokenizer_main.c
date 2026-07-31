/* tiner-tok — treina/inspeciona o tokenizador BPE.
 *
 * Uso:
 *   tiner-tok train <corpus.txt> <out.tok> [vocab=512] [max_bytes=4194304]
 *   tiner-tok encode <file.tok> "texto"
 *   tiner-tok roundtrip <file.tok> "texto"
 */
#include "tiner/tokenizer.h"
#include "tiner/util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr,
            "uso:\n"
            "  tiner-tok train <corpus.txt> <out.tok> [vocab] [max_bytes]\n"
            "  tiner-tok encode <file.tok> \"texto\"\n"
            "  tiner-tok roundtrip <file.tok> \"texto\"\n");
        return 1;
    }
    const char *cmd = argv[1];

    if (!strcmp(cmd, "train")) {
        if (argc < 4) { fprintf(stderr, "faltam args\n"); return 1; }
        int vocab = argc > 4 ? atoi(argv[4]) : 512;
        long maxb = argc > 5 ? atol(argv[5]) : 4 * 1024 * 1024;
        size_t len = 0; char *text = tn_read_file(argv[2], &len);
        if (!text) { fprintf(stderr, "nao abriu %s\n", argv[2]); return 1; }
        if ((long)len > maxb) len = maxb;
        TnTokenizer *t = tn_tok_create();
        tn_tok_train(t, text, len, vocab);
        tn_tok_save(t, argv[3]);
        printf("treinado vocab=%d -> %s\n", tn_tok_vocab_size(t), argv[3]);
        tn_tok_free(t); free(text);
        return 0;
    }

    TnTokenizer *t = tn_tok_load(argv[2]);
    if (!t) { fprintf(stderr, "nao carregou %s\n", argv[2]); return 1; }
    const char *text = argc > 3 ? argv[3] : "";
    int ids[4096];
    int n = tn_tok_encode(t, text, strlen(text), ids, 4096, 0, 0);

    if (!strcmp(cmd, "encode")) {
        printf("%d tokens:", n);
        for (int i = 0; i < n; ++i) printf(" %d", ids[i]);
        printf("\n");
    } else if (!strcmp(cmd, "roundtrip")) {
        char buf[8192];
        tn_tok_decode(t, ids, n, buf, sizeof buf);
        printf("in : %s\nout: %s\nmatch: %s\n", text, buf,
               strcmp(text, buf) == 0 ? "SIM" : "NAO");
    }
    tn_tok_free(t);
    return 0;
}
