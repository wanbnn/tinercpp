/* Tokenizador: roundtrip (inclui UTF-8/vazio/quebras), determinismo e save/load. */
#include "tiner/tokenizer.h"
#include "tiner/util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    int fails = 0;
    size_t len = 0; char *txt = tn_read_file(argc > 1 ? argv[1] : "data/corpus.txt", &len);
    if (!txt) { printf("[FAIL] abrir corpus\nRESULT FAIL\n"); return 1; }
    if (len > 500000) len = 500000;

    TnTokenizer *t = tn_tok_create();
    tn_tok_train(t, txt, len, 512);
    int V = tn_tok_vocab_size(t);
    int vok = V > TN_BASE_VOCAB && V <= 512;
    printf("%s treino BPE (vocab=%d)\n", vok ? "[PASS]" : "[FAIL]", V); if (!vok) fails++;

    const char *cases[] = {
        "Ola, mundo!",
        "Acentuacao: cao, coracao, e, agua, leao",
        "Acentos reais: \xC3\xA9 \xC3\xA7 \xC3\xA3 \xC3\xB5 \xC3\x8a",
        "",
        "linha um\nlinha dois\nlinha tres",
        "Numeros 123 + 456 = 579 (?!)",
        "   espacos   e   tabs\tfim"
    };
    int ncases = (int)(sizeof(cases) / sizeof(cases[0]));
    int ids[8192]; char out[16384];
    for (int i = 0; i < ncases; ++i) {
        int n = tn_tok_encode(t, cases[i], strlen(cases[i]), ids, 8192, 0, 0);
        tn_tok_decode(t, ids, n, out, sizeof out);
        int rt = strcmp(cases[i], out) == 0;
        printf("%s roundtrip[%d] (%d tokens)\n", rt ? "[PASS]" : "[FAIL]", i, n); if (!rt) fails++;
    }

    /* determinismo: mesma entrada -> mesmos ids */
    int a[4096], b[4096];
    int na = tn_tok_encode(t, cases[1], strlen(cases[1]), a, 4096, 1, 1);
    int nb = tn_tok_encode(t, cases[1], strlen(cases[1]), b, 4096, 1, 1);
    int det = (na == nb) && memcmp(a, b, sizeof(int) * na) == 0;
    printf("%s encode deterministico\n", det ? "[PASS]" : "[FAIL]"); if (!det) fails++;

    int has_bos = na > 0 && a[0] == TN_BOS;
    int has_eos = na > 0 && a[na - 1] == TN_EOS;
    printf("%s BOS/EOS aplicados\n", (has_bos && has_eos) ? "[PASS]" : "[FAIL]");
    if (!(has_bos && has_eos)) fails++;

    /* save/load -> mesmos ids */
    const char *tp = "tests/bin/_tmp.tok";
    tn_tok_save(t, tp);
    TnTokenizer *t2 = tn_tok_load(tp);
    int ld = t2 != NULL && tn_tok_vocab_size(t2) == V;
    printf("%s save/load tokenizer\n", ld ? "[PASS]" : "[FAIL]"); if (!ld) fails++;
    if (t2) {
        int c[4096]; int nc = tn_tok_encode(t2, cases[1], strlen(cases[1]), c, 4096, 1, 1);
        int same = (nc == na) && memcmp(a, c, sizeof(int) * na) == 0;
        printf("%s ids iguais apos load\n", same ? "[PASS]" : "[FAIL]"); if (!same) fails++;
        tn_tok_free(t2);
    }

    tn_tok_free(t); free(txt);
    printf("RESULT %s\n", fails ? "FAIL" : "OK");
    return fails ? 1 : 0;
}
