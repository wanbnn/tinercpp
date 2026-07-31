#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gera um corpus sintético de conversa simples em português (domínio estreito).

Formato de turno (uma linha de usuário, uma de assistente, linha em branco):
    Usuário: <entrada>
    Assistente: <resposta>

Domínio propositalmente pequeno e repetitivo: é o que torna um modelo minúsculo
capaz de aprender a responder (abordagem estilo TinyStories). Uso:
    python tools/make_chat_data.py data/chat_ptbr.txt [n_dialogos]
"""
import sys, random

# intents: (peso, [entradas], [respostas]); peso = quantas vezes mais frequente
INTENTS = [
    (6, [  # saudação + bem-estar (alvo principal)
        "Olá, tudo bem?", "Oi, tudo bem?", "Olá!", "Oi!", "Bom dia!",
        "Boa tarde!", "Boa noite!", "E aí, tudo certo?", "Oi, como vai?",
        "Olá, como você está?", "Oi, tudo bem com você?", "Olá, bom dia!",
    ], [
        "Sim, estou bem! Em que posso te ajudar?",
        "Olá! Estou bem, obrigado. Como posso ajudar?",
        "Oi! Tudo ótimo. Em que posso ajudar você?",
        "Estou bem, obrigado por perguntar! E você?",
        "Tudo bem sim! Como posso te ajudar hoje?",
        "Olá! Tudo bem, e com você? Posso ajudar em algo?",
    ]),
    (2, [  # nome / identidade
        "Qual é o seu nome?", "Como você se chama?", "Quem é você?",
        "Você tem nome?",
    ], [
        "Eu sou o tiner, seu assistente. Como posso ajudar?",
        "Meu nome é tiner. Em que posso te ajudar?",
        "Sou o tiner, um assistente de conversa. O que você precisa?",
    ]),
    (2, [  # pedido de ajuda
        "Você pode me ajudar?", "Preciso de ajuda.", "Pode me ajudar com uma dúvida?",
        "Me ajuda?",
    ], [
        "Claro! Me diga o que você precisa.",
        "Com certeza! Qual é a sua dúvida?",
        "Posso sim! Conte o que você precisa.",
    ]),
    (2, [  # agradecimento
        "Obrigado!", "Muito obrigado!", "Valeu!", "Obrigada!",
    ], [
        "De nada! Precisa de mais alguma coisa?",
        "Por nada! Estou aqui para ajudar.",
        "Imagina! Posso ajudar em mais algo?",
    ]),
    (2, [  # despedida
        "Tchau!", "Até logo!", "Adeus!", "Até mais!",
    ], [
        "Até logo! Foi um prazer ajudar.",
        "Tchau! Volte sempre que precisar.",
        "Até mais! Tenha um ótimo dia.",
    ]),
    (1, [  # bem-estar direto
        "Como você está?", "Tudo bem?", "Como vai você?",
    ], [
        "Estou bem, obrigado por perguntar! E você?",
        "Tudo ótimo! Em que posso te ajudar?",
        "Estou bem! Como posso ajudar você?",
    ]),
    (1, [  # o que faz
        "O que você faz?", "Como você funciona?", "Para que você serve?",
    ], [
        "Eu respondo perguntas simples e converso com você. É só perguntar!",
        "Converso e ajudo com dúvidas simples. O que você precisa?",
    ]),
    (1, [  # fatos simples (capital)
        "Qual é a capital do Brasil?", "Qual a capital do Brasil?",
    ], ["A capital do Brasil é Brasília."]),
    (1, ["Qual é a capital da França?"], ["A capital da França é Paris."]),
    (1, ["Qual é a capital de Portugal?"], ["A capital de Portugal é Lisboa."]),
    (1, [  # conta simples
        "Quanto é dois mais dois?", "Quanto é 2 mais 2?",
    ], ["Dois mais dois é igual a quatro."]),
    (1, ["Quanto é três mais três?"], ["Três mais três é igual a seis."]),
]

def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "data/chat_ptbr.txt"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
    rng = random.Random(1234)
    # expande os intents pelo peso
    bag = []
    for w, us, as_ in INTENTS:
        bag += [(us, as_)] * w
    lines = []
    for _ in range(n):
        us, as_ = rng.choice(bag)
        u = rng.choice(us); a = rng.choice(as_)
        lines.append("Usuário: %s\nAssistente: %s\n" % (u, a))
    rng.shuffle(lines)
    text = "\n".join(lines)
    open(out, "w", encoding="utf-8").write(text)
    print("escrito %s: %d diálogos, %.2f KB" % (out, n, len(text) / 1024))

if __name__ == "__main__":
    main()
