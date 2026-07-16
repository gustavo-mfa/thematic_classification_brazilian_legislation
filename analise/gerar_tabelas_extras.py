"""
Gera tabelas comparativas EXTRAS (nao usadas no artigo) a partir dos
relatorios de texto de ../pipeline/outputs/. Nenhum treino e nenhum modelo
carregado: tudo e parsing dos classification_reports e das secoes tabulares
ja gravadas pelos scripts do pipeline, entao os numeros sao exatamente os
oficiais de cada avaliacao.

Fontes:
 - outputs/training_report.txt                        -- SVM, split aleatorio
 - outputs/relatorio_split_temporal.txt               -- SVM, split temporal
 - outputs/modelo_transformer/training_report.txt     -- BERT, aleatorio
 - outputs/modelo_transformer_temporal/training_report.txt -- BERT, temporal
 - outputs/triagem/relatorio_triagem.txt              -- triagem, aleatorio
 - outputs/triagem/relatorio_triagem_temporal.txt     -- triagem, temporal

Saidas em figuras/ (booktabs simples, decimal com virgula como na
tab_comparacao_modelos): tabelas por classe do BERT e da triagem (ambos os
protocolos), F1 agregado dos 3 modelos por tema, drift aleatorio->temporal
por tema, sensibilidade ao limiar lado a lado, desempenho por ano, mudancas
de prevalencia e pares mais confundidos.

Uso:  python gerar_tabelas_extras.py
"""
import os
import re
import sys

DIRETORIO = os.path.dirname(os.path.abspath(__file__))
DIR_OUTPUTS = os.path.join(os.path.dirname(DIRETORIO), "pipeline", "outputs")
DIRETORIO_SAIDA = os.path.join(DIRETORIO, "figuras")

RELATORIOS = {
    ("svm", "alea"): os.path.join(DIR_OUTPUTS, "training_report.txt"),
    ("svm", "temp"): os.path.join(DIR_OUTPUTS, "relatorio_split_temporal.txt"),
    ("bert", "alea"): os.path.join(DIR_OUTPUTS, "modelo_transformer",
                                   "training_report.txt"),
    ("bert", "temp"): os.path.join(DIR_OUTPUTS, "modelo_transformer_temporal",
                                   "training_report.txt"),
    ("tri", "alea"): os.path.join(DIR_OUTPUTS, "triagem", "relatorio_triagem.txt"),
    ("tri", "temp"): os.path.join(DIR_OUTPUTS, "triagem",
                                  "relatorio_triagem_temporal.txt"),
}


def ler(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def fmt(x, casas=3):
    return f"{x:.{casas}f}".replace(".", ",")


def fmt_delta(x, casas=3):
    """Delta com sinal explicito; menos tipografico em modo matematico."""
    s = f"{x:+.{casas}f}".replace(".", ",")
    return s.replace("-", "$-$") if s.startswith("-") else s


def milhar(n):
    return f"{n:,}".replace(",", ".")


def salvar_tabela_tex(tex, nome):
    with open(os.path.join(DIRETORIO_SAIDA, f"{nome}.tex"), "w",
              encoding="utf-8") as f:
        f.write(tex)
    print(f"  tabela: {nome}.tex")


def parse_por_classe(path):
    """Extrai {tema: (precisao, revocacao, f1, suporte)} de um
    classification_report salvo em texto."""
    padrao = re.compile(
        r"^\s*(.+?)\s{2,}(\d\.\d+)\s+(\d\.\d+)\s+(\d\.\d+)\s+(\d+)\s*$", re.M)
    classes = {}
    for m in padrao.finditer(ler(path)):
        nome = m.group(1).strip()
        if nome.endswith("avg"):
            continue
        classes[nome] = (float(m.group(2)), float(m.group(3)),
                         float(m.group(4)), int(m.group(5)))
    return classes


# --------------------------------------------- por classe (um modelo) --------

def tabela_por_classe(chave, nome_arquivo):
    classes = parse_por_classe(RELATORIOS[chave])
    ordenado = sorted(classes.items(), key=lambda kv: kv[1][2], reverse=True)
    corpo = "\n".join(
        f"  {tema} & {fmt(p)} & {fmt(r)} & {fmt(f1)} & {sup} \\\\"
        for tema, (p, r, f1, sup) in ordenado)
    tex = ("\\begin{tabular}{lrrrr}\n\\hline\n"
           "\\textbf{Tema} & \\textbf{Precisão} & \\textbf{Revocação} & "
           "\\textbf{F1} & \\textbf{Suporte} \\\\\n\\hline\n"
           + corpo + "\n\\hline\n\\end{tabular}\n")
    salvar_tabela_tex(tex, nome_arquivo)


# --------------------------------------------- F1 dos 3 modelos por tema -----

def tabela_f1_modelos(protocolo, nome_arquivo):
    """Tema x {SVM, BERT, triagem} no MESMO teste do protocolo; melhor F1 da
    linha em negrito (empates: todos)."""
    svm = parse_por_classe(RELATORIOS[("svm", protocolo)])
    bert = parse_por_classe(RELATORIOS[("bert", protocolo)])
    tri = parse_por_classe(RELATORIOS[("tri", protocolo)])
    assert set(svm) == set(bert) == set(tri), "conjuntos de classes divergem"

    linhas = []
    for tema in sorted(svm, key=lambda t: svm[t][2], reverse=True):
        sup = svm[tema][3]
        f1s = (svm[tema][2], bert[tema][2], tri[tema][2])
        melhor = max(f1s)
        celulas = [f"\\textbf{{{fmt(v)}}}" if v == melhor else fmt(v)
                   for v in f1s]
        delta = bert[tema][2] - svm[tema][2]
        linhas.append(f"  {tema} & {sup} & {celulas[0]} & {celulas[1]} & "
                      f"{celulas[2]} & {fmt_delta(delta)} \\\\")
    tex = ("\\begin{tabular}{lrrrrr}\n\\hline\n"
           " & & \\multicolumn{3}{c}{\\textbf{F1 por modelo}} & \\\\\n"
           "\\textbf{Tema} & \\textbf{Suporte} & SVM & BERT & Triagem & "
           "$\\Delta$ BERT$-$SVM \\\\\n\\hline\n"
           + "\n".join(linhas) + "\n\\hline\n\\end{tabular}\n")
    salvar_tabela_tex(tex, nome_arquivo)


# --------------------------------------------- drift aleatorio -> temporal ---

def tabela_drift():
    """F1 por tema nos dois protocolos, para SVM e BERT, ordenado do maior
    tombo do SVM ao maior ganho: evidencia quais classes sofrem com o drift
    pos-2021 e o quanto o BERT amortece cada caso."""
    dados = {chave: parse_por_classe(path) for chave, path in RELATORIOS.items()
             if chave[0] in ("svm", "bert")}
    temas = sorted(dados[("svm", "alea")],
                   key=lambda t: dados[("svm", "temp")][t][2]
                   - dados[("svm", "alea")][t][2])
    linhas = []
    for tema in temas:
        sa, st = dados[("svm", "alea")][tema][2], dados[("svm", "temp")][tema][2]
        ba, bt = dados[("bert", "alea")][tema][2], dados[("bert", "temp")][tema][2]
        linhas.append(
            f"  {tema} & {fmt(sa)} & {fmt(st)} & {fmt_delta(st - sa)} & "
            f"{fmt(ba)} & {fmt(bt)} & {fmt_delta(bt - ba)} \\\\")
    tex = ("\\begin{tabular}{lrrrrrr}\n\\hline\n"
           " & \\multicolumn{3}{c}{\\textbf{SVM}} & "
           "\\multicolumn{3}{c}{\\textbf{BERTimbau}} \\\\\n"
           "\\textbf{Tema} & Aleat. & Temp. & $\\Delta$ & "
           "Aleat. & Temp. & $\\Delta$ \\\\\n\\hline\n"
           + "\n".join(linhas) + "\n\\hline\n\\end{tabular}\n")
    salvar_tabela_tex(tex, "tab_drift_f1_por_classe")


# --------------------------------------------- sensibilidade ao limiar -------

def parse_sweep(path):
    padrao = re.compile(
        r"^\s*([\d.]+) \|\s*([\d.]+)% \|\s*([\d.]+) \|\s*([\d.]+)"
        r"(\s*<- calibrado)?\s*$", re.M)
    return [(float(m.group(1)), float(m.group(2)), float(m.group(3)),
             float(m.group(4)), bool(m.group(5)))
            for m in padrao.finditer(ler(path))]


def tabela_sensibilidade_limiar():
    """Varredura de limiar no teste, dois protocolos lado a lado; o limiar
    calibrado (escolhido so no treino) marcado com dagger."""
    alea = parse_sweep(RELATORIOS[("tri", "alea")])
    temp = parse_sweep(RELATORIOS[("tri", "temp")])
    assert len(alea) == len(temp)

    def lado(l):
        lim, esc, acc, f1, cal = l
        marca = "$^\\dagger$" if cal else ""
        return f"{fmt(lim, 2)}{marca} & {fmt(esc, 1)}\\% & {fmt(acc)} & {fmt(f1)}"

    linhas = [f"  {lado(a)} & {lado(t)} \\\\" for a, t in zip(alea, temp)]
    tex = ("\\begin{tabular}{rrrrrrrr}\n\\hline\n"
           "\\multicolumn{4}{c}{\\textbf{Aleatório estratificado}} & "
           "\\multicolumn{4}{c}{\\textbf{Temporal}} \\\\\n"
           "Limiar & Escal. & Acur. & F1-macro & "
           "Limiar & Escal. & Acur. & F1-macro \\\\\n\\hline\n"
           + "\n".join(linhas)
           + "\n\\hline\n\\multicolumn{8}{l}{\\footnotesize $^\\dagger$limiar "
             "calibrado no treino (alvo: 95\\% de acurácia nos aceitos).} \\\\\n"
             "\\end{tabular}\n")
    salvar_tabela_tex(tex, "tab_sensibilidade_limiar")


# --------------------------------------------- desempenho por ano ------------

def tabela_por_ano():
    padrao = re.compile(r"^\s*(\d{4}) \|\s*(\d+) \|\s*([\d.]+) \|\s*([\d.]+)\s*$",
                        re.M)
    linhas = [
        f"  {m.group(1)} & {milhar(int(m.group(2)))} & "
        f"{fmt(float(m.group(3)))} & {fmt(float(m.group(4)))} \\\\"
        for m in padrao.finditer(ler(RELATORIOS[("svm", "temp")]))]
    tex = ("\\begin{tabular}{lrrr}\n\\hline\n"
           "\\textbf{Ano do teste} & \\textbf{Exemplos} & \\textbf{Acurácia} & "
           "\\textbf{F1-macro} \\\\\n\\hline\n"
           + "\n".join(linhas) + "\n\\hline\n\\end{tabular}\n")
    salvar_tabela_tex(tex, "tab_desempenho_por_ano")


# --------------------------------------------- prevalencia treino -> teste ---

def tabela_prevalencia():
    padrao = re.compile(
        r"^\s*([+-][\d.]+)\s+(.+?)\s+\(([\d.]+)% -> ([\d.]+)%\)\s*$", re.M)
    linhas = [
        f"  {m.group(2)} & {fmt(float(m.group(3)), 2)}\\% & "
        f"{fmt(float(m.group(4)), 2)}\\% & {fmt_delta(float(m.group(1)), 2)} \\\\"
        for m in padrao.finditer(ler(RELATORIOS[("svm", "temp")]))]
    tex = ("\\begin{tabular}{lrrr}\n\\hline\n"
           "\\textbf{Tema} & \\textbf{Treino ($\\leq$2021)} & "
           "\\textbf{Teste (2022--2026)} & \\textbf{$\\Delta$ p.p.} \\\\\n\\hline\n"
           + "\n".join(linhas) + "\n\\hline\n\\end{tabular}\n")
    salvar_tabela_tex(tex, "tab_prevalencia_temporal")


# --------------------------------------------- pares mais confundidos --------

def tabela_pares_confundidos():
    padrao = re.compile(r"^\s*(\d+)\s{2}(.+?)\s+->\s+(.+?)\s*$", re.M)
    texto = ler(RELATORIOS[("svm", "alea")])
    secao = texto.split("mais confundidos ===", 1)[1]
    linhas = [f"  {m.group(2)} & {m.group(3)} & {m.group(1)} \\\\"
              for m in padrao.finditer(secao)]
    tex = ("\\begin{tabular}{llr}\n\\hline\n"
           "\\textbf{Classe verdadeira} & \\textbf{Classe prevista} & "
           "\\textbf{Casos} \\\\\n\\hline\n"
           + "\n".join(linhas) + "\n\\hline\n\\end{tabular}\n")
    salvar_tabela_tex(tex, "tab_pares_confundidos")


def main():
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(DIRETORIO_SAIDA, exist_ok=True)
    print(f"Gerando tabelas extras em {DIRETORIO_SAIDA}\n")

    tabela_por_classe(("bert", "alea"), "tab_bert_por_classe")
    tabela_por_classe(("tri", "alea"), "tab_triagem_por_classe")
    tabela_por_classe(("svm", "temp"), "tab_svm_por_classe_temporal")
    tabela_por_classe(("bert", "temp"), "tab_bert_por_classe_temporal")
    tabela_por_classe(("tri", "temp"), "tab_triagem_por_classe_temporal")
    tabela_f1_modelos("alea", "tab_f1_por_classe_modelos")
    tabela_f1_modelos("temp", "tab_f1_por_classe_modelos_temporal")
    tabela_drift()
    tabela_sensibilidade_limiar()
    tabela_por_ano()
    tabela_prevalencia()
    tabela_pares_confundidos()
    print("\nConcluído.")


if __name__ == "__main__":
    main()
