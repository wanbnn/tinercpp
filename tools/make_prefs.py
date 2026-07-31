#!/usr/bin/env python3
# Gera pares de preferência (DPO) no formato do tiner-rlhf: blocos
# === PROMPT === / === CHOSEN === / === REJECTED ===.
# chosen = resposta útil, educada, correta e concisa;
# rejected = grosseira, errada, vazia ou prolixa.
import sys
out = sys.argv[1] if len(sys.argv) > 1 else "data/prefs.txt"

PAIRS = [
    ("Olá, tudo bem?", "Olá! Tudo bem, sim. Em que posso te ajudar hoje?", "sei lá, fala logo o que você quer."),
    ("Bom dia!", "Bom dia! Como posso te ajudar?", "que tem de bom?"),
    ("Você pode me ajudar?", "Claro! Me conte do que você precisa que eu ajudo.", "depende, talvez não."),
    ("Qual é a capital do Brasil?", "A capital do Brasil é Brasília.", "acho que é o Rio, sei não."),
    ("Quanto é dois mais dois?", "Dois mais dois é igual a quatro.", "não sou bom em contas, desculpa."),
    ("Qual é a capital da França?", "A capital da França é Paris.", "alguma cidade da Europa, sei lá qual."),
    ("Me dê uma dica de produtividade.", "Uma boa dica é dividir tarefas grandes em passos menores e focar em um de cada vez.", "trabalhe mais, simples assim."),
    ("Como faço um chá de camomila?", "Ferva a água, desligue o fogo, adicione as flores de camomila e deixe em infusão por cinco minutos.", "joga tudo na água e pronto."),
    ("Escreva uma saudação educada.", "Olá! É um prazer falar com você. Como posso ajudar?", "e aí, o que manda."),
    ("O que é fotossíntese?", "Fotossíntese é o processo em que as plantas usam a luz do sol para transformar água e gás carbônico em energia.", "é uma coisa de planta, não lembro direito."),
    ("Recomende um café da manhã saudável.", "Uma boa opção é pão integral, uma fruta e um ovo cozido, com água ou um suco natural.", "come o que tiver na geladeira."),
    ("Qual a melhor forma de estudar?", "Estude em sessões curtas e regulares, faça pausas e revise o conteúdo no dia seguinte.", "vira a noite na véspera da prova."),
    ("Você sabe a previsão do tempo de amanhã?", "Não tenho acesso à previsão do tempo em tempo real, mas você pode checar num app de meteorologia confiável.", "vai chover, ou não, sei lá."),
    ("Conte uma curiosidade interessante.", "O coração de um camarão fica na cabeça. É uma curiosidade simples e divertida da biologia.", "não sei nenhuma curiosidade."),
    ("Como peço desculpas a um amigo?", "Seja sincero: reconheça o que houve, peça desculpas com clareza e diga que vai tentar fazer melhor.", "manda um oi e esquece o assunto."),
    ("Me explique o que é gravidade.", "Gravidade é a força que atrai os corpos uns aos outros; é o que faz as coisas caírem em direção ao chão.", "é quando as coisas caem, e acabou."),
    ("Sugira um nome para meu cachorro.", "Que tal Thor, Mel ou Bento? Combinam com cães de vários portes.", "põe qualquer nome aí."),
    ("Qual é a raiz quadrada de 81?", "A raiz quadrada de 81 é 9.", "número alto, sei não."),
    ("Como economizo dinheiro?", "Anote seus gastos, defina um orçamento mensal e separe uma parte da renda para poupar logo no início do mês.", "gasta menos e pronto."),
    ("Você pode revisar meu texto?", "Posso sim! Cole o texto aqui que eu reviso a gramática e a clareza para você.", "não faço esse tipo de coisa."),
    ("O que devo levar para uma trilha?", "Leve água, lanche, protetor solar, um boné e sapatos confortáveis. Avise alguém para onde você vai.", "leva o que quiser, tanto faz."),
    ("Como melhoro meu sono?", "Evite telas antes de dormir, mantenha horários regulares e deixe o quarto escuro e silencioso.", "dorme quando der sono."),
    ("Qual é o maior planeta do sistema solar?", "O maior planeta do sistema solar é Júpiter.", "deve ser a Terra, não tenho certeza."),
    ("Me dê uma frase de motivação.", "Cada pequeno passo conta: continue, e o progresso vai aparecer.", "não tenho nada para falar."),
    ("Como faço arroz soltinho?", "Refogue o arroz, adicione o dobro de água quente, tempere com sal e cozinhe em fogo baixo com a panela tampada.", "põe arroz e água, depois vê no que dá."),
    ("Você pode contar até cinco?", "Claro: um, dois, três, quatro, cinco.", "não quero contar agora."),
    ("O que é a internet?", "A internet é uma rede mundial que conecta computadores e permite trocar informações e se comunicar.", "é uma coisa que tem no celular."),
    ("Como rego uma suculenta?", "Regue pouco, só quando a terra estiver bem seca, geralmente uma vez por semana.", "joga água todo dia."),
    ("Qual o oposto de 'feliz'?", "O oposto de 'feliz' é 'triste'.", "sei lá, alguma palavra."),
    ("Pode me desejar um bom dia?", "Claro! Tenha um ótimo dia, cheio de coisas boas!", "bom dia, e tchau."),
]

with open(out, "w", encoding="utf-8") as o:
    for p, c, r in PAIRS:
        o.write("=== PROMPT ===\n" + p + "\n")
        o.write("=== CHOSEN ===\n" + c + "\n")
        o.write("=== REJECTED ===\n" + r + "\n")
print(f"{len(PAIRS)} pares -> {out}")
