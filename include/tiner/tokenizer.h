/* tokenizer.h — BPE byte-level próprio.
 *
 * Vocabulário = 256 bytes + tokens especiais + merges aprendidos.
 * IDs especiais base: PAD=256, BOS=257, EOS=258, UNK=259.
 * Tokens de CHAT (v2): USR=260, ASST=261, EOT=262. Merges começam em `base`.
 *
 * Compatibilidade: a base é por-tokenizador. Arquivos antigos (TKN1, 4 especiais)
 * carregam com base=260 — modelos pré-special-tokens continuam funcionando. Novos
 * tokenizadores (TKN2) têm 7 especiais e base=263, e o encode reconhece os
 * marcadores literais "<|user|>", "<|assistant|>", "<|eot|>" como ids atômicos.
 */
#ifndef TINER_TOKENIZER_H
#define TINER_TOKENIZER_H

#include <stdint.h>

#define TN_PAD 256
#define TN_BOS 257
#define TN_EOS 258
#define TN_UNK 259
#define TN_USR 260   /* <|user|>      — início de turno do usuário        */
#define TN_ASST 261  /* <|assistant|> — início de turno do assistente     */
#define TN_EOT 262   /* <|eot|>       — fim de turno (sinal de PARADA)     */
#define TN_SYS 263   /* <|system|>    — mensagem de sistema (persona)      */
#define TN_N_SPECIAL 8
#define TN_N_SPECIAL_V1 4                    /* arquivos antigos (TKN1)        */
#define TN_BASE_VOCAB (256 + TN_N_SPECIAL)   /* 264 (novos tokenizadores)      */

typedef struct TnTokenizer TnTokenizer;

TnTokenizer *tn_tok_create(void);
void         tn_tok_free(TnTokenizer *t);

/* Treina merges a partir do corpus (UTF-8) até atingir target_vocab. */
void tn_tok_train(TnTokenizer *t, const char *text, size_t len, int target_vocab);

int  tn_tok_vocab_size(const TnTokenizer *t);

/* nº de ids especiais: 4 = legado (sem chat tokens), 7 = tem USR/ASST/EOT. */
int  tn_tok_n_special(const TnTokenizer *t);

/* Codifica text -> ids. Retorna nº de ids escritos (<= max_out). */
int  tn_tok_encode(const TnTokenizer *t, const char *text, size_t len,
                   int *out, int max_out, int add_bos, int add_eos);

/* Decodifica ids -> bytes UTF-8. Retorna nº de bytes escritos. */
int  tn_tok_decode(const TnTokenizer *t, const int *ids, int n,
                   char *out, int max_out);

int  tn_tok_save(const TnTokenizer *t, const char *path);
TnTokenizer *tn_tok_load(const char *path);

#endif /* TINER_TOKENIZER_H */
