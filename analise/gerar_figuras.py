"""
Gera as figuras e tabelas do artigo a partir dos artefatos de ../pipeline/.

Fontes (nenhum treino é executado aqui):
 - ../pipeline/data/dataset_temas_v4.csv    -- corpus curado
 - ../pipeline/data/provenance.json         -- etapas de curadoria (funil)
 - ../pipeline/outputs/modelo_tema.joblib   -- predições no MESMO split 80/20
 - ../pipeline/outputs/training_report.txt  -- números da validação cruzada
 - ../pipeline/outputs/modelo_transformer*/training_report.txt -- BERTs no teste
 - ../pipeline/outputs/triagem/relatorio_triagem*.txt          -- triagens no teste
 - ../pipeline/outputs/metadados_*.json     -- split aleatório x temporal
 - ../dados_camara/*.csv (cache bruto)      -- série "ANTES da curadoria" das
   figuras comparativas, recomputada pela mesma ingestão de build_dataset.py
   (rode `python ../pipeline/build_dataset.py` antes, para popular o cache)

Saídas em figuras/: .pdf (usados no artigo) e .png (300 dpi, conferência
visual); tabelas .tex (booktabs) usadas no artigo.

Uso:  python gerar_figuras.py
"""
import json
import os
import re
import sys

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

DIRETORIO = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(DIRETORIO)
DIR_PIPELINE = os.path.join(RAIZ, "pipeline")
sys.path.insert(0, DIR_PIPELINE)

from comum import carregar_dataset, carregar_splits, MIN_POR_CLASSE  # noqa: E402

ARQUIVO_PROVENIENCIA = os.path.join(DIR_PIPELINE, "data", "provenance.json")
ARQUIVO_MODELO = os.path.join(DIR_PIPELINE, "outputs", "modelo_tema.joblib")
ARQUIVO_RELATORIO = os.path.join(DIR_PIPELINE, "outputs", "training_report.txt")
ARQUIVO_RELATORIO_BERT = os.path.join(DIR_PIPELINE, "outputs", "modelo_transformer",
                                      "training_report.txt")
ARQUIVO_RELATORIO_BERT_TEMPORAL = os.path.join(
    DIR_PIPELINE, "outputs", "modelo_transformer_temporal", "training_report.txt")
ARQUIVO_RELATORIO_TRIAGEM = os.path.join(DIR_PIPELINE, "outputs", "triagem",
                                         "relatorio_triagem.txt")
ARQUIVO_RELATORIO_TRIAGEM_TEMPORAL = os.path.join(
    DIR_PIPELINE, "outputs", "triagem", "relatorio_triagem_temporal.txt")
ARQUIVO_METADADOS_MODELO = os.path.join(DIR_PIPELINE, "outputs", "metadados_modelo.json")
ARQUIVO_METADADOS_TEMPORAL = os.path.join(DIR_PIPELINE, "outputs",
                                          "metadados_split_temporal.json")
ARQUIVO_RELATORIO_TEMPORAL = os.path.join(DIR_PIPELINE, "outputs",
                                          "relatorio_split_temporal.txt")
DIRETORIO_SAIDA = os.path.join(DIRETORIO, "figuras")

_CACHE_BRUTO = None


def carregar_bruto():
    """Reconstrói o dado PRÉ-curadoria (merge de tema único por ano) com a
    mesma função de ingestão de build_dataset.py, lendo o cache bruto
    ../dados_camara/. Substitui a antiga dependência do CSV da baseline
    legada: a distribuição 'antes' passa a vir da mesma fonte da 'depois'."""
    global _CACHE_BRUTO
    if _CACHE_BRUTO is None:
        from build_dataset import carregar_ano
        with open(ARQUIVO_PROVENIENCIA, encoding="utf-8") as f:
            params = json.load(f)["parametros"]
        frames = []
        for ano in range(params["ano_inicio"], params["ano_fim"] + 1):
            df_ano = carregar_ano(ano, fontes=[])
            if df_ano is not None:
                frames.append(df_ano)
        _CACHE_BRUTO = pd.concat(frames, ignore_index=True)
    return _CACHE_BRUTO

# --- Identidade visual (paleta validada; superfície clara p/ impressão) ---
# Princípios desta revisão:
#  * cada figura é desenhada JÁ no tamanho de impressão (o \includegraphics
#    usa a largura natural), então o corpo de fonte declarado é o corpo
#    impresso -- nada de texto de 9 pt reduzido a 4 pt pelo LaTeX;
#  * nenhuma caixa de legenda: a decodificação vai na legenda (caption) do
#    artigo e em rótulos diretos posicionados em área comprovadamente vazia;
#  * grade e eixos recessivos, marcas à frente.
COR_SERIE = "#2a78d6"       # azul, série única (magnitude)
CORES_MODELOS = ["#2a78d6", "#1baf7a", "#eda100"]  # ordem categórica fixa
COR_ANTES = "#c3c2b7"       # neutro p/ a série "antes da curadoria"
COR_TINTA = "#0b0b0b"
COR_SECUNDARIA = "#52514e"
COR_MUTED = "#898781"
COR_GRADE = "#e1e0d9"
COR_EIXO = "#c3c2b7"
RAMPA_AZUL = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
              "#256abf", "#184f95", "#0d366b"]
CMAP_SEQ = LinearSegmentedColormap.from_list("azul_seq", RAMPA_AZUL)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "text.color": COR_TINTA,
    "axes.edgecolor": COR_EIXO,
    "axes.labelcolor": COR_SECUNDARIA,
    "axes.linewidth": 0.8,
    "xtick.color": COR_MUTED,
    "ytick.color": COR_MUTED,
    "grid.color": COR_GRADE,
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.bbox": "tight",
})


def milhar(x, _pos=None):
    """1.234 em vez de 1234 (separador de milhar pt-BR) nos eixos."""
    return f"{int(x):,}".replace(",", ".")


def limpar_eixos(ax, grade="x"):
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    if grade:
        ax.grid(axis=grade, linewidth=0.6, color=COR_GRADE)
        ax.set_axisbelow(True)


def salvar(fig, nome):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(DIRETORIO_SAIDA, f"{nome}.{ext}"),
                    dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"  figura: {nome}.pdf / .png")


def salvar_tabela_tex(linhas_tex, nome):
    with open(os.path.join(DIRETORIO_SAIDA, f"{nome}.tex"), "w", encoding="utf-8") as f:
        f.write(linhas_tex)
    print(f"  tabela: {nome}.tex")


# ------------------------------------------------ distribuição antes/depois --

def figura_distribuicao(df4):
    antes = carregar_bruto()["tema"].value_counts()
    depois = df4["tema"].value_counts()
    temas = antes.sort_values(ascending=True).index  # ordena pelo "antes"

    y = np.arange(len(temas))
    fig, ax = plt.subplots(figsize=(4.6, 6.0))
    ax.barh(y + 0.21, [antes.get(t, 0) for t in temas], height=0.38,
            color=COR_ANTES)
    ax.barh(y - 0.21, [depois.get(t, 0) for t in temas], height=0.38,
            color=COR_SERIE)
    ax.set_yticks(y, temas, fontsize=7)
    for yi, t in zip(y, temas):
        if depois.get(t, 0) == 0:
            ax.text(antes.get(t, 0) + 200, yi - 0.21, "excluído",
                    va="center", fontsize=7, color=COR_SECUNDARIA, style="italic")

    # Rotulagem direta no par do topo (Comunicações): a barra cinza é longa o
    # bastante para receber o rótulo DENTRO dela, e a azul é curta, deixando
    # todo o espaço à direita livre -- sem caixa de legenda.
    t_topo, y_topo = temas[-1], y[-1]
    ax.text(antes[t_topo] - 250, y_topo + 0.21, "bruto (2001–2026)",
            ha="right", va="center", fontsize=7, color=COR_TINTA)
    ax.text(depois.get(t_topo, 0) + 250, y_topo - 0.21, "curado (v4)",
            ha="left", va="center", fontsize=7, color=COR_SECUNDARIA)

    ax.set_xlabel("Proposições de tema único")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(milhar))
    limpar_eixos(ax, grade="x")
    salvar(fig, "fig_distribuicao_temas")


# ------------------------------------------------ comprimento e outliers -----

def figura_comprimento():
    bruto = carregar_bruto()
    tam = bruto["ementa"].fillna("").str.len().clip(upper=2600)
    fig, ax = plt.subplots(figsize=(4.6, 2.1))
    ax.hist(tam, bins=80, color=COR_SERIE)
    ax.set_yscale("log")
    # Rótulos dos cortes ACIMA da área de dados (coordenada y em fração dos
    # eixos, > 1): no miolo do gráfico eles colidiriam com as barras altas.
    trans = ax.get_xaxis_transform()
    for corte, rotulo, ha, dx in ((20, "corte inferior: 20", "left", 25),
                                  (2000, "corte superior: 2.000", "right", -25)):
        ax.axvline(corte, color=COR_SECUNDARIA, lw=1.1, ls=":")
        ax.text(corte + dx, 1.04, rotulo, transform=trans, clip_on=False,
                ha=ha, fontsize=7.5, color=COR_SECUNDARIA)
    ax.set_xlabel("Caracteres na ementa (dados brutos; truncado em 2.600)")
    ax.set_ylabel("Proposições (log)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(milhar))
    limpar_eixos(ax, grade="y")
    salvar(fig, "fig_comprimento_texto")


# ------------------------------------------------ funil de curadoria (tabela) -

def tabela_curadoria():
    with open(ARQUIVO_PROVENIENCIA, encoding="utf-8") as f:
        prov = json.load(f)
    nomes = {
        "ingestao": "Ingestão (merge tema único, 2001–2026)",
        "ementa_vazia": "Ementa vazia",
        "id_duplicado": "\\texttt{id} duplicado entre anos",
        "ementa_lixo": "Ementa-lixo ($<$20 caracteres, $<$3 palavras ou sem letras)",
        "ementa_gigante": "Ementa gigante ($>$2.000 caracteres, $\\approx$P99,9)",
        "boilerplate_outorga": "\\textit{Boilerplate} de outorga de radiodifusão",
        "texto_conflitante": "Texto idêntico com temas conflitantes",
        "texto_duplicado": "Texto idêntico com mesmo tema (mantém 1)",
        "temas_excluidos": "Temas excluídos por curadoria semântica",
    }
    linhas = []
    for e in prov["etapas_curadoria"]:
        nome = nomes.get(e["etapa"], e["etapa"])
        rem = "--" if e["removidas"] is None else f"{e['removidas']:,}".replace(",", ".")
        dep = f"{e['linhas_depois']:,}".replace(",", ".")
        linhas.append(f"  {nome} & {rem} & {dep} \\\\")
    tex = ("\\begin{tabular}{lrr}\n\\hline\n"
           "\\textbf{Etapa} & \\textbf{Removidas} & \\textbf{Restantes} \\\\\n\\hline\n"
           + "\n".join(linhas) + "\n\\hline\n\\end{tabular}\n")
    salvar_tabela_tex(tex, "tab_etapas_curadoria")


# ------------------------------------------------ validação cruzada ----------

def figura_cv():
    with open(ARQUIVO_RELATORIO, encoding="utf-8") as f:
        texto = f.read()
    linhas = re.findall(r"^(\w+)\s+F1-macro = ([\d.]+) \(\+/- ([\d.]+)\)",
                        texto, re.MULTILINE)
    nomes = [n for n, _, _ in linhas]
    medias = [float(m) for _, m, _ in linhas]
    stds = [float(s) for _, _, s in linhas]

    fig, ax = plt.subplots(figsize=(4.6, 1.7))
    y = np.arange(len(nomes))[::-1]
    ax.barh(y, medias, xerr=stds, color=CORES_MODELOS[:len(nomes)], height=0.6,
            error_kw={"ecolor": COR_SECUNDARIA, "elinewidth": 1})
    ax.set_yticks(y, nomes, fontsize=8)
    for yi, m in zip(y, medias):
        ax.text(m + 0.012, yi, f"{m:.3f}", va="center", fontsize=8,
                color=COR_SECUNDARIA)
    ax.set_xlim(0, max(medias) * 1.22)
    ax.set_xlabel("F1-macro (validação cruzada, 5 dobras estratificadas)")
    limpar_eixos(ax, grade="x")
    salvar(fig, "fig_cv_comparacao")


# ------------------------------------------------ avaliação no teste ---------

def avaliacao_teste():
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 classification_report, confusion_matrix,
                                 f1_score)

    _, X_test, _, y_test = carregar_splits()
    pipeline = joblib.load(ARQUIVO_MODELO)
    y_pred = pipeline.predict(X_test)
    classes = sorted(pd.unique(y_test))

    rel = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    por_classe = pd.DataFrame({
        "Tema": classes,
        "P": [rel[c]["precision"] for c in classes],
        "R": [rel[c]["recall"] for c in classes],
        "F1": [rel[c]["f1-score"] for c in classes],
        "Suporte": [int(rel[c]["support"]) for c in classes],
    }).sort_values("F1", ascending=False)

    # Tabela por classe (booktabs simples)
    corpo = "\n".join(
        f"  {l.Tema} & {l.P:.3f} & {l.R:.3f} & {l.F1:.3f} & {l.Suporte} \\\\"
        for l in por_classe.itertuples())
    tex = ("\\begin{tabular}{lrrrr}\n\\hline\n"
           "\\textbf{Tema} & \\textbf{Precisão} & \\textbf{Revocação} & "
           "\\textbf{F1} & \\textbf{Suporte} \\\\\n\\hline\n"
           + corpo + "\n\\hline\n\\end{tabular}\n")
    salvar_tabela_tex(tex, "tab_metricas_por_classe")

    print(f"  teste: acc={accuracy_score(y_test, y_pred):.4f} "
          f"bal_acc={balanced_accuracy_score(y_test, y_pred):.4f} "
          f"f1_macro={f1_score(y_test, y_pred, average='macro'):.4f}")

    # F1 x suporte (efeito do desbalanceamento); rótulos só nos extremos
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.scatter(por_classe["Suporte"], por_classe["F1"], s=34, color=COR_SERIE,
               edgecolors="white", linewidths=1)
    ax.set_xscale("log")
    ax.set_xlabel("Exemplos de teste da classe (escala log)")
    ax.set_ylabel("F1 da classe")
    limpar_eixos(ax, grade="both")
    destaques = pd.concat([por_classe.nsmallest(3, "F1"),
                           por_classe.nlargest(2, "Suporte"),
                           por_classe.nlargest(1, "F1")])
    for _, linha in destaques.drop_duplicates("Tema").iterrows():
        ax.annotate(linha["Tema"], (linha["Suporte"], linha["F1"]),
                    textcoords="offset points", xytext=(6, -3),
                    fontsize=7.5, color=COR_SECUNDARIA)
    salvar(fig, "fig_f1_vs_suporte")

    # Matriz de confusão normalizada por linha. O colorbar fica compacto e
    # sem título (a caption do artigo explica a normalização); ticks em
    # 0/0,5/1 bastam para ancorar a escala.
    mc = confusion_matrix(y_test, y_pred, labels=classes, normalize="true")
    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    im = ax.imshow(mc, cmap=CMAP_SEQ, vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(classes)), classes, fontsize=6.5)
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe verdadeira")
    cbar = fig.colorbar(im, ax=ax, shrink=0.72, ticks=[0, 0.5, 1], pad=0.02)
    cbar.ax.tick_params(labelsize=7)
    cbar.outline.set_visible(False)
    salvar(fig, "fig_matriz_confusao")


# ------------------------------------------------ comparação de modelos ------

def _parse_relatorio_classificacao(path):
    """Extrai (acurácia, revocação macro = acurácia balanceada, F1-macro) das
    linhas finais de um classification_report salvo em texto."""
    with open(path, encoding="utf-8") as f:
        texto = f.read()
    acc = float(re.search(r"^\s*accuracy\s+([\d.]+)\s+\d+\s*$", texto, re.M).group(1))
    m = re.search(r"^\s*macro avg\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", texto, re.M)
    return acc, float(m.group(2)), float(m.group(3))


def _parse_escalados(path):
    with open(path, encoding="utf-8") as f:
        texto = f.read()
    return re.search(r"Escalonados: ([\d,.]+)%", texto).group(1).replace(".", ",")


def tabela_comparacao_modelos():
    """Tabela unificada: 3 modelos x 2 protocolos (aleatório e temporal).
    Cada célula vem do classification_report do respectivo teste."""
    fontes = {
        ("svm", "alea"): ARQUIVO_RELATORIO,
        ("bert", "alea"): ARQUIVO_RELATORIO_BERT,
        ("tri", "alea"): ARQUIVO_RELATORIO_TRIAGEM,
        ("svm", "temp"): ARQUIVO_RELATORIO_TEMPORAL,
        ("bert", "temp"): ARQUIVO_RELATORIO_BERT_TEMPORAL,
        ("tri", "temp"): ARQUIVO_RELATORIO_TRIAGEM_TEMPORAL,
    }
    m = {chave: _parse_relatorio_classificacao(path) for chave, path in fontes.items()}

    def fmt(x):
        return f"{x:.3f}".replace(".", ",")

    def linha(nome_tex, chave):
        a = m[(chave, "alea")]
        t = m[(chave, "temp")]
        return (f"  {nome_tex} & {fmt(a[0])} & {fmt(a[1])} & {fmt(a[2])} & "
                f"{fmt(t[0])} & {fmt(t[1])} & {fmt(t[2])} \\\\")

    tex = (
        "\\begin{tabular}{lrrrrrr}\n\\hline\n"
        " & \\multicolumn{3}{c}{\\textbf{Aleatório estratificado}} & "
        "\\multicolumn{3}{c}{\\textbf{Temporal ($\\leq$2021 / 2022--2026)}} \\\\\n"
        "\\textbf{Modelo} & Acur. & Ac. bal. & F1-macro & Acur. & Ac. bal. & F1-macro \\\\\n"
        "\\hline\n"
        + linha("TF-IDF + SVM linear", "svm") + "\n"
        + linha("BERTimbau (\\textit{fine-tuned})", "bert") + "\n"
        + linha("Triagem (SVM $\\to$ BERT)", "tri") + "\n"
        "\\hline\n\\end{tabular}\n")
    salvar_tabela_tex(tex, "tab_comparacao_modelos")

    esc_a = _parse_escalados(ARQUIVO_RELATORIO_TRIAGEM)
    esc_t = _parse_escalados(ARQUIVO_RELATORIO_TRIAGEM_TEMPORAL)
    print(f"  escalonamento da triagem: {esc_a}% (aleatório) | {esc_t}% (temporal)")
    for chave, nome in (("svm", "SVM"), ("bert", "BERT"), ("tri", "triagem")):
        a, t = m[(chave, "alea")], m[(chave, "temp")]
        print(f"  {nome:8s} alea {a[0]:.3f}/{a[2]:.3f} | temporal {t[0]:.3f}/{t[2]:.3f}")

    with open(ARQUIVO_METADADOS_TEMPORAL, encoding="utf-8") as f:
        anos = json.load(f)["metricas_por_ano"]
    print("  SVM temporal por ano: " + " | ".join(
        f"{a}: acc {v['acuracia']:.3f} f1 {v['f1_macro']:.3f}" for a, v in anos.items()))


def figura_triagem():
    """Sensibilidade da triagem ao limiar nos dois protocolos (varredura dos
    relatórios de teste), em dois painéis com eixos idênticos."""
    def parse_sweep(path):
        with open(path, encoding="utf-8") as f:
            texto = f.read()
        pontos = re.findall(
            r"^\s*([\d.]+) \|\s*([\d.]+)% \|\s*([\d.]+) \|\s*([\d.]+)(\s*<- calibrado)?\s*$",
            texto, re.M)
        return ([float(p[1]) for p in pontos], [float(p[2]) for p in pontos],
                [float(p[3]) for p in pontos], [bool(p[4]) for p in pontos])

    paineis = [("Split aleatório", ARQUIVO_RELATORIO_TRIAGEM),
               ("Split temporal", ARQUIVO_RELATORIO_TRIAGEM_TEMPORAL)]
    fig, eixos = plt.subplots(1, 2, figsize=(5.7, 2.2), sharey=True)
    for i, (ax, (titulo, path)) in enumerate(zip(eixos, paineis)):
        esc, acc, f1, calibrado = parse_sweep(path)
        ax.plot(esc, acc, marker="o", ms=4.5, lw=1.8, color=CORES_MODELOS[0])
        ax.plot(esc, f1, marker="s", ms=4.5, lw=1.8, color=CORES_MODELOS[1])
        # Rótulo do limiar calibrado na faixa inferior (abaixo do mínimo das
        # curvas, que nunca chega lá por causa da margem de eixo).
        trans = ax.get_xaxis_transform()
        for e, c in zip(esc, calibrado):
            if c:
                ax.axvline(e, color=COR_SECUNDARIA, lw=0.9, ls=":")
                ax.text(e + 1.0, 0.03, "calibrado", transform=trans,
                        fontsize=7, color=COR_SECUNDARIA)
        if i == 0:
            # Rotulagem direta em vez de caixa de legenda: as duas curvas são
            # quase planas e separadas por ~30% da altura do eixo, então o
            # rótulo logo acima do meio de cada curva não colide com nada.
            x_meio = esc[len(esc) // 2]
            ax.annotate("Acurácia", (x_meio, np.interp(x_meio, esc, acc)),
                        textcoords="offset points", xytext=(0, 6),
                        ha="center", fontsize=7.5, color=COR_SECUNDARIA)
            ax.annotate("F1-macro", (x_meio, np.interp(x_meio, esc, f1)),
                        textcoords="offset points", xytext=(0, 6),
                        ha="center", fontsize=7.5, color=COR_SECUNDARIA)
        ax.margins(y=0.14)
        ax.set_title(titulo, fontsize=9, color=COR_TINTA)
        ax.set_xlabel("Casos escalados ao BERT (% do teste)")
        limpar_eixos(ax, grade="both")
    eixos[0].set_ylabel("Métrica no teste")
    salvar(fig, "fig_triagem_sensibilidade")


# ------------------------------------------------ evolução das abordagens ----

def figura_evolucao():
    # Rótulos alinhados ao texto do artigo ("Tentativa 1/2...") e aos nomes
    # das pastas do repositório (historico/tentativa1_..., pipeline/).
    caixas = [
        ("Tentativa 1", "Partir do projeto\ne rastrear até a lei",
         "Rótulo: tema curado.\nCasar projeto→lei falha;\ntexto integral raro.", False),
        ("Tentativa 2", "Enumerar leis no\nLexML / Senado",
         "Texto integral ~85%.\nRótulo: indexação livre,\n2.000+ termos.", False),
        ("Baseline inicial", "Tema curado da\nCâmara + ementa + ML",
         "~31 classes definidas.\nEntrada = ementa.\nSem curadoria de dados.", False),
        ("Pipeline final", "Curadoria de dados\n+ proveniência",
         "Outliers, duplicatas e\nboilerplate tratados;\n28 classes, 94,8 mil ex.", True),
    ]
    fig, ax = plt.subplots(figsize=(6.3, 1.9))
    ax.set_xlim(-0.2, 43.2)
    ax.set_ylim(0, 10)
    ax.set_aspect("auto")
    ax.axis("off")
    for i, (ver, titulo, corpo, destaque) in enumerate(caixas):
        x = i * 11
        cor_borda = "#1baf7a" if destaque else COR_EIXO
        cor_fundo = "#eef7f2" if destaque else "#f4f3ef"
        caixa = plt.Rectangle((x, 0.4), 10, 9.2, facecolor=cor_fundo,
                              edgecolor=cor_borda, linewidth=1.6 if destaque else 1,
                              zorder=2, joinstyle="round")
        ax.add_patch(caixa)
        ax.text(x + 5, 8.2, ver, ha="center", fontsize=8.5, fontweight="bold",
                color="#1baf7a" if destaque else COR_MUTED)
        ax.text(x + 5, 5.9, titulo, ha="center", va="center", fontsize=6.6,
                fontweight="bold", color=COR_TINTA)
        ax.text(x + 5, 2.6, corpo, ha="center", va="center", fontsize=6.2,
                color=COR_SECUNDARIA)
        if i < len(caixas) - 1:
            ax.annotate("", xy=(x + 10.95, 5), xytext=(x + 10.05, 5),
                        arrowprops=dict(arrowstyle="->", lw=1.3, color=COR_SECUNDARIA))
    salvar(fig, "fig_evolucao_abordagens")


def main():
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(DIRETORIO_SAIDA, exist_ok=True)

    df4 = carregar_dataset(MIN_POR_CLASSE)
    print(f"Dataset v4: {len(df4)} linhas. Gerando artefatos em {DIRETORIO_SAIDA}\n")

    figura_evolucao()
    figura_distribuicao(df4)
    figura_comprimento()
    tabela_curadoria()
    figura_cv()
    avaliacao_teste()
    tabela_comparacao_modelos()
    figura_triagem()
    print("\nConcluído.")


if __name__ == "__main__":
    main()
