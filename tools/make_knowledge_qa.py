#!/usr/bin/env python3
# Augmentação AMPLA de conhecimento em português, no formato de chat com special
# tokens: <|user|>pergunta<|assistant|>resposta<|eot|>
#
# Motivo (diagnóstico): os fatos que o modelo erra NÃO estão no corpus na FORMA DE
# PERGUNTA (medido: "oposto de feliz"=0, "capital da Argentina"=0, "três vezes
# três"=0 ocorrências). Sem ver a pergunta, o modelo não aprende a recuperar o
# fato. Aqui geramos cobertura ampla (não mira o benchmark — ele é uma amostra
# minúscula disto): capitais do mundo, antônimos, aritmética por extenso, ciência
# básica. Cada fato em várias formulações p/ redundância sem cópia idêntica.
import random

random.seed(42)
EOT = "<|eot|>"
def turn(q, a): return f"<|user|>{q}<|assistant|>{a}{EOT}\n"

out = []

# ---------------------------------------------------------------- capitais
CAPITAIS = {
    "Brasil": "Brasília", "Portugal": "Lisboa", "França": "Paris", "Itália": "Roma",
    "Espanha": "Madri", "Alemanha": "Berlim", "Argentina": "Buenos Aires",
    "Japão": "Tóquio", "China": "Pequim", "Estados Unidos": "Washington",
    "Inglaterra": "Londres", "Reino Unido": "Londres", "Canadá": "Ottawa",
    "México": "Cidade do México", "Chile": "Santiago", "Uruguai": "Montevidéu",
    "Paraguai": "Assunção", "Bolívia": "La Paz", "Peru": "Lima", "Colômbia": "Bogotá",
    "Venezuela": "Caracas", "Equador": "Quito", "Rússia": "Moscou", "Egito": "Cairo",
    "Grécia": "Atenas", "Holanda": "Amsterdã", "Bélgica": "Bruxelas", "Suíça": "Berna",
    "Áustria": "Viena", "Suécia": "Estocolmo", "Noruega": "Oslo", "Dinamarca": "Copenhague",
    "Finlândia": "Helsinque", "Polônia": "Varsóvia", "Irlanda": "Dublin",
    "Austrália": "Camberra", "Índia": "Nova Délhi", "Coreia do Sul": "Seul",
    "Turquia": "Ancara", "Marrocos": "Rabat", "Cuba": "Havana", "Angola": "Luanda",
    "Moçambique": "Maputo", "África do Sul": "Pretória",
}
CAP_Q = ["Qual é a capital de {p}?", "Qual a capital de {p}?",
         "Qual é a capital do {p}?", "Me diga a capital de {p}."]
for pais, cap in CAPITAIS.items():
    art = "do " if pais in ("Brasil","Japão","Canadá","México","Chile","Uruguai",
        "Paraguai","Peru","Egito","Reino Unido","Equador","Marrocos") else "de "
    for tmpl in CAP_Q:
        q = tmpl.replace("{p}", pais)
        # corrige "de/do" duplicado nos templates fixos
        q = q.replace("capital de do ", "capital do ").replace("capital do de ", "capital de ")
        out.append(turn(q, f"A capital {art}{pais} é {cap}."))

# ---------------------------------------------------------------- antônimos
ANTONIMOS = {
    "feliz": "triste", "quente": "frio", "grande": "pequeno", "alto": "baixo",
    "rápido": "lento", "claro": "escuro", "cheio": "vazio", "novo": "velho",
    "forte": "fraco", "bom": "ruim", "certo": "errado", "perto": "longe",
    "aberto": "fechado", "limpo": "sujo", "fácil": "difícil", "rico": "pobre",
    "duro": "mole", "seco": "molhado", "doce": "amargo", "leve": "pesado",
    "largo": "estreito", "primeiro": "último", "começo": "fim", "dia": "noite",
    "amor": "ódio", "verdade": "mentira", "sim": "não", "subir": "descer",
    "entrar": "sair", "ganhar": "perder", "lembrar": "esquecer", "barato": "caro",
}
ANT_Q = ["Qual é o oposto de '{x}'?", "Qual é o oposto de {x}?",
         "Qual o contrário de {x}?", "Qual é o antônimo de {x}?"]
for x, y in ANTONIMOS.items():
    for tmpl in ANT_Q:
        out.append(turn(tmpl.replace("{x}", x), f"O oposto de {x} é {y}."))
        out.append(turn(tmpl.replace("{x}", y), f"O oposto de {y} é {x}."))

# ---------------------------------------------------------------- números por extenso
UNI = ["zero","um","dois","três","quatro","cinco","seis","sete","oito","nove",
       "dez","onze","doze","treze","catorze","quinze","dezesseis","dezessete",
       "dezoito","dezenove","vinte"]
DEZ = {30:"trinta",40:"quarenta",50:"cinquenta",60:"sessenta",70:"setenta",
       80:"oitenta",90:"noventa",100:"cem"}
def ext(n):
    if n <= 20: return UNI[n]
    if n in DEZ: return DEZ[n]
    if n < 100:
        d = (n//10)*10; u = n%10
        base = {20:"vinte",30:"trinta",40:"quarenta",50:"cinquenta",60:"sessenta",
                70:"setenta",80:"oitenta",90:"noventa"}[d]
        return base + (f" e {UNI[u]}" if u else "")
    return str(n)

# ---------------------------------------------------------------- aritmética
def add_arith(q, a):
    out.append(turn(q, a))

# soma e subtração por extenso (0..20) + multiplicação (tabuada 0..10)
for a in range(0, 13):
    for b in range(0, 13):
        s = a + b
        add_arith(f"Quanto é {ext(a)} mais {ext(b)}?",
                  f"{ext(a).capitalize()} mais {ext(b)} é igual a {ext(s)}.")
        if a >= b:
            add_arith(f"Quanto é {ext(a)} menos {ext(b)}?",
                      f"{ext(a).capitalize()} menos {ext(b)} é igual a {ext(a-b)}.")
for a in range(0, 11):
    for b in range(0, 11):
        p = a * b
        nome = ext(p) if p <= 100 else str(p)
        add_arith(f"Quanto é {ext(a)} vezes {ext(b)}?",
                  f"{ext(a).capitalize()} vezes {ext(b)} é igual a {nome}.")
# raízes quadradas perfeitas
for r in range(1, 13):
    add_arith(f"Qual é a raiz quadrada de {r*r}?",
              f"A raiz quadrada de {r*r} é {ext(r)}.")
    add_arith(f"Quanto é a raiz quadrada de {r*r}?",
              f"A raiz quadrada de {r*r} é {ext(r)}.")
# dobro e metade
for n in range(1, 21):
    add_arith(f"Qual é o dobro de {ext(n)}?", f"O dobro de {ext(n)} é {ext(2*n)}.")
    if n % 2 == 0:
        add_arith(f"Qual é a metade de {ext(n)}?", f"A metade de {ext(n)} é {ext(n//2)}.")

# ---------------------------------------------------------------- ciência / mundo
FATOS = [
    ("Qual é o maior planeta do sistema solar?", "O maior planeta do sistema solar é Júpiter."),
    ("Qual é o menor planeta do sistema solar?", "O menor planeta do sistema solar é Mercúrio."),
    ("Qual planeta é conhecido como planeta vermelho?", "Marte é conhecido como o planeta vermelho."),
    ("Em qual planeta nós vivemos?", "Nós vivemos no planeta Terra."),
    ("Qual é o planeta em que vivemos?", "Vivemos no planeta Terra."),
    ("Qual estrela ilumina a Terra durante o dia?", "O Sol ilumina a Terra durante o dia."),
    ("Qual é a estrela mais próxima da Terra?", "A estrela mais próxima da Terra é o Sol."),
    ("Qual gás respiramos para viver?", "Respiramos oxigênio para viver."),
    ("Qual gás precisamos para respirar?", "Precisamos de oxigênio para respirar."),
    ("Qual gás as plantas absorvem do ar?", "As plantas absorvem gás carbônico do ar."),
    ("Do que é feita a água?", "A água é feita de hidrogênio e oxigênio."),
    ("Qual é a fórmula química da água?", "A fórmula química da água é H2O."),
    ("Quantos planetas há no sistema solar?", "Há oito planetas no sistema solar."),
    ("Qual é o satélite natural da Terra?", "O satélite natural da Terra é a Lua."),
    ("O que as plantas produzem na fotossíntese?", "Na fotossíntese, as plantas produzem oxigênio e glicose."),
    ("Qual é o maior oceano do mundo?", "O maior oceano do mundo é o Pacífico."),
    ("Qual é o maior país do mundo em área?", "O maior país do mundo em área é a Rússia."),
    ("Qual é o rio mais extenso do Brasil?", "O rio mais extenso do Brasil é o Amazonas."),
    ("Quantos continentes existem?", "Existem seis continentes."),
    ("Qual é o animal terrestre mais alto?", "O animal terrestre mais alto é a girafa."),
    ("Qual é o maior mamífero do mundo?", "O maior mamífero do mundo é a baleia-azul."),
    ("Qual órgão bombeia o sangue no corpo?", "O coração bombeia o sangue no corpo."),
    ("Quantos dias tem uma semana?", "Uma semana tem sete dias."),
    ("Quantos meses tem um ano?", "Um ano tem doze meses."),
    ("Quantas horas tem um dia?", "Um dia tem vinte e quatro horas."),
    ("De que cor é o céu durante o dia?", "Durante o dia, o céu é azul."),
    ("Qual é a cor da grama?", "A grama é verde."),
]
FATOS_Q2 = {  # formulações extras p/ alguns fatos-chave
    "O maior planeta do sistema solar é Júpiter.": ["Qual o maior planeta?", "Que planeta é o maior?"],
    "Respiramos oxigênio para viver.": ["Que gás respiramos?", "Qual gás é essencial para a respiração?"],
}
for q, a in FATOS:
    out.append(turn(q, a))
    for q2 in FATOS_Q2.get(a, []):
        out.append(turn(q2, a))

# ---------------------------------------------------------------- saudações / identidade
IDENT = [
    ("Qual é o seu nome?", "Eu sou o tiner, seu assistente."),
    ("Qual o seu nome?", "Meu nome é tiner. Sou seu assistente."),
    ("Quem é você?", "Eu sou o tiner, um assistente de conversa."),
    ("O que você é?", "Sou o tiner, um assistente que responde perguntas em português."),
    ("Você pode me ajudar?", "Sim, claro! Em que posso ajudar?"),
    ("Você consegue me ajudar?", "Sim, posso ajudar. Qual é a sua dúvida?"),
    ("Me ajuda?", "Posso sim! Conte o que você precisa."),
    ("Olá, tudo bem?", "Olá! Estou bem, obrigado. Como posso ajudar?"),
    ("Oi!", "Oi! Como posso te ajudar hoje?"),
    ("Bom dia!", "Bom dia! Em que posso ajudar?"),
    ("Boa tarde!", "Boa tarde! Como posso ajudar?"),
    ("Boa noite!", "Boa noite! Posso ajudar em algo?"),
    ("Obrigado!", "De nada! Precisando, é só chamar."),
]
for q, a in IDENT:
    for _ in range(3):  # reforça identidade/saudação (poucas, repetidas)
        out.append(turn(q, a))

random.shuffle(out)
with open("data/knowledge_qa.txt", "w", encoding="utf-8") as f:
    f.writelines(out)

import os
print(f"knowledge_qa: {len(out)} pares Q&A -> data/knowledge_qa.txt "
      f"({os.path.getsize('data/knowledge_qa.txt')/1024:.0f} KB)")
