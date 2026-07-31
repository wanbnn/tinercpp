/* optim.h — AdamW com gradient clipping global. */
#ifndef TINER_OPTIM_H
#define TINER_OPTIM_H

#include "tiner/model.h"

typedef struct TnAdam TnAdam;

TnAdam *tn_adam_create(TnModel *m, float beta1, float beta2,
                       float eps, float weight_decay);
void    tn_adam_free(TnAdam *o);

/* Faz um passo. grad_clip<=0 desativa o clipping. Retorna a norma global do
 * gradiente (antes do clip). Não zera os gradientes. */
float   tn_adam_step(TnAdam *o, TnModel *m, float lr, float grad_clip);

#endif /* TINER_OPTIM_H */
