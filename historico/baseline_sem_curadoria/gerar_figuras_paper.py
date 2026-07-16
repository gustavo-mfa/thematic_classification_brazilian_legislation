"""
Gera as figuras e tabelas do artigo sobre o pipeline v2_camara.

Fontes de dados (nenhum treino é executado aqui):
 - dataset_temas_camara.csv        -- estatísticas do corpus
 - modelo_tema.joblib              -- predições no MESMO split 80/20 dos
                                      relatórios (semente 42, filtro de classe
                                      rara), para matriz de confusão e métricas
                                      por classe
 - training_report.txt             -- números da validação cruzada (parse)
 - triagem/relatorio_triagem.txt   -- curva de sensibilidade ao limiar (parse;
                                      opcional)
 - modelo_transformer/training_report.txt -- métricas do BERT (parse; opcional)

Guarda de consistência: artefatos mais antigos que o dataset_temas_camara.csv
foram gerados sobre outra versão do corpus; as seções correspondentes são
puladas com aviso em vez de publicar números inválidos.

Saídas em paper_assets/: figuras .png (300 dpi) e .pdf; tabelas .tex (booktabs)
e .csv. Rótulos em português, prontos para o artigo.

Uso:  python gerar_figuras_paper.py
"""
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
ARQUIVO_DATASET = os.path.join(DIRETORIO, "dataset_temas_camara.csv")
ARQUIVO_MODELO = os.path.join(DIRETORIO, "modelo_tema.joblib")
ARQUIVO_RELATORIO = os.path.join(DIRETORIO, "training_report.txt")
ARQUIVO_TRIAGEM = os.path.join(DIRETORIO, "triagem", "relatorio_triagem.txt")
ARQUIVO_BERT = os.path.join(DIRETORIO, "modelo_transformer", "training_report.txt")
DIRETORIO_SAIDA = os.path.join(DIRETORIO, "paper_assets")

SEMENTE = 42
MIN_POR_CLASSE = 20

# --- Identidade visual (paleta validada; superfície clara p/ impressão) ---
COR_SERIE = "#2a78d6"       # azul, série única (magnitude)
CORES_MODELOS = ["#2a78d6", "#1baf7a", "#eda100"]  # ordem categórica fixa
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
    "font.size": 9,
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


def montar_texto(df):
    """Idêntico a train_classifier.py."""
    ementa = df["ementa"].fillna("").str.strip()
    detalhada = df["ementa_detalhada"].fillna("").str.strip()
    usar_detalhada = (detalhada != "") & (detalhada != ementa)
    return (ementa + " " + detalhada.where(usar_detalhada, "")).str.strip()


def limpar_eixos(ax, grade="x"):
    """Chrome recessivo: sem molduras, grade em hairline atrás dos dados."""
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
    print(f"  figura: {nome}.png / .pdf")


def salvar_tabela(df, nome, indice=False, casas=3):
    df.to_csv(os.path.join(DIRETORIO_SAIDA, f"{nome}.csv"),
              index=indice, encoding="utf-8")
    tex = df.to_latex(index=indice, float_format=f"%.{casas}f",
                      escape=True, column_format=None)
    with open(os.path.join(DIRETORIO_SAIDA, f"{nome}.tex"), "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"  tabela: {nome}.csv / .tex")


def esta_atualizado(caminho):
    """Artefato gerado depois da última reconstrução do dataset?"""
    return (os.path.exists(caminho)
            and os.path.getmtime(caminho) >= os.path.getmtime(ARQUIVO_DATASET))


# ---------------------------------------------------------------- dataset ---

def figuras_dataset(df):
    contagem = df["tema"].value_counts()

    # Distribuição de classes (magnitude -> barras horizontais, um só matiz)
    fig, ax = plt.subplots(figsize=(6.5, 7))
    ordem = contagem.sort_values()
    ax.barh(ordem.index, ordem.values, color=COR_SERIE, height=0.72)
    ax.set_xlabel("Proposições (tema único)")
    limpar_eixos(ax, grade="x")
    ax.tick_params(axis="y", labelsize=7.5)
    salvar(fig, "fig_distribuicao_temas")

    # Volume por ano (ano == 0 é ruído de origem; excluído da figura)
    por_ano = df[df["ano"] > 0]["ano"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ax.bar(por_ano.index.astype(int), por_ano.values, color=COR_SERIE, width=0.75)
    ax.set_xlabel("Ano da proposição")
    ax.set_ylabel("Proposições")
    limpar_eixos(ax, grade="y")
    salvar(fig, "fig_proposicoes_por_ano")

    # Comprimento do texto de entrada (palavras)
    n_palavras = montar_texto(df).str.split().str.len()
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ax.hist(n_palavras.clip(upper=200), bins=50, color=COR_SERIE)
    ax.set_xlabel("Palavras no texto de entrada (truncado em 200)")
    ax.set_ylabel("Proposições")
    limpar_eixos(ax, grade="y")
    salvar(fig, "fig_comprimento_texto")

    # Tabela-resumo do corpus
    validas = contagem[contagem >= MIN_POR_CLASSE]
    anos = df[df["ano"] > 0]["ano"]
    resumo = pd.DataFrame({
        "Característica": [
            "Proposições (tema único)",
            "Temas distintos",
            f"Temas com ≥ {MIN_POR_CLASSE} exemplos (usados)",
            "Período coberto",
            "Mediana de palavras por texto",
            "Tema mais frequente",
            "Tema menos frequente (usado)",
        ],
        "Valor": [
            f"{len(df):,}".replace(",", "."),
            str(df["tema"].nunique()),
            str(len(validas)),
            f"{int(anos.min())}–{int(anos.max())}",
            str(int(n_palavras.median())),
            f"{contagem.index[0]} ({contagem.iloc[0] / len(df):.1%})",
            f"{validas.index[-1]} ({validas.iloc[-1] / len(df):.2%})",
        ],
    })
    salvar_tabela(resumo, "tab_dataset_resumo")


# ------------------------------------------------- validação cruzada (CV) ---

def figura_cv():
    """Parse do bloco de CV do training_report.txt."""
    if not esta_atualizado(ARQUIVO_RELATORIO):
        print("AVISO: training_report.txt ausente ou anterior ao dataset atual "
              "-- rode train_classifier.py; seção de CV pulada.")
        return
    with open(ARQUIVO_RELATORIO, encoding="utf-8") as f:
        texto = f.read()
    padrao = re.compile(r"^(\w[\w]*)\s+F1-macro = ([\d.]+) \(\+/- ([\d.]+)\)",
                        re.MULTILINE)
    linhas = padrao.findall(texto)
    if not linhas:
        print("AVISO: bloco de CV não encontrado no training_report.txt.")
        return
    nomes = [n for n, _, _ in linhas]
    medias = [float(m) for _, m, _ in linhas]
    stds = [float(s) for _, _, s in linhas]

    fig, ax = plt.subplots(figsize=(5.0, 1.9))
    y = np.arange(len(nomes))[::-1]
    ax.barh(y, medias, xerr=stds, color=CORES_MODELOS[:len(nomes)], height=0.6,
            error_kw={"ecolor": COR_SECUNDARIA, "elinewidth": 1})
    ax.set_yticks(y, nomes)
    # 3 barras: rótulo direto do valor é apropriado
    for yi, m in zip(y, medias):
        ax.text(m + 0.012, yi, f"{m:.3f}", va="center", fontsize=8,
                color=COR_SECUNDARIA)
    ax.set_xlim(0, max(medias) * 1.22)
    ax.set_xlabel("F1-macro (validação cruzada, 5 dobras)")
    limpar_eixos(ax, grade="x")
    salvar(fig, "fig_cv_comparacao")

    salvar_tabela(pd.DataFrame({
        "Modelo": nomes,
        "F1-macro (CV)": medias,
        "Desvio-padrão": stds,
    }), "tab_cv_comparacao")


# ------------------------------------------- avaliação no teste (recompute) ---

def avaliacao_teste(df):
    """Reproduz o split dos relatórios e prediz o teste com o modelo salvo."""
    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix, f1_score)
    from sklearn.model_selection import train_test_split

    if not esta_atualizado(ARQUIVO_MODELO):
        print("AVISO: modelo_tema.joblib ausente ou anterior ao dataset atual "
              "-- rode train_classifier.py; seções de teste puladas.")
        return

    df = df.copy()
    df["texto"] = montar_texto(df)
    df = df[df["texto"] != ""]
    contagem = df["tema"].value_counts()
    df = df[df["tema"].isin(contagem[contagem >= MIN_POR_CLASSE].index)]

    _, X_test, _, y_test = train_test_split(
        df["texto"], df["tema"], test_size=0.2, stratify=df["tema"],
        random_state=SEMENTE)

    pipeline = joblib.load(ARQUIVO_MODELO)
    y_pred = pipeline.predict(X_test)
    classes = sorted(y_test.unique())

    # Tabela por classe
    rel = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    por_classe = pd.DataFrame({
        "Tema": classes,
        "Precisão": [rel[c]["precision"] for c in classes],
        "Revocação": [rel[c]["recall"] for c in classes],
        "F1": [rel[c]["f1-score"] for c in classes],
        "Suporte": [int(rel[c]["support"]) for c in classes],
    }).sort_values("F1", ascending=False)
    salvar_tabela(por_classe, "tab_metricas_por_classe")

    salvar_tabela(pd.DataFrame({
        "Métrica": ["Acurácia", "F1-macro", "F1-ponderado", "Exemplos de teste"],
        "Valor": [f"{accuracy_score(y_test, y_pred):.4f}",
                  f"{f1_score(y_test, y_pred, average='macro'):.4f}",
                  f"{f1_score(y_test, y_pred, average='weighted'):.4f}",
                  f"{len(y_test):,}".replace(",", ".")],
    }), "tab_metricas_globais")

    # F1 por classe (magnitude -> barras, um matiz)
    fig, ax = plt.subplots(figsize=(6.5, 7))
    ordem = por_classe.sort_values("F1")
    ax.barh(ordem["Tema"], ordem["F1"], color=COR_SERIE, height=0.72)
    ax.set_xlabel("F1 no conjunto de teste")
    ax.set_xlim(0, 1)
    limpar_eixos(ax, grade="x")
    ax.tick_params(axis="y", labelsize=7.5)
    salvar(fig, "fig_f1_por_classe")

    # F1 x suporte (efeito do desbalanceamento); rótulos só nos extremos
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(por_classe["Suporte"], por_classe["F1"], s=28, color=COR_SERIE,
               edgecolors="white", linewidths=1)
    ax.set_xscale("log")
    ax.set_xlabel("Exemplos de teste da classe (escala log)")
    ax.set_ylabel("F1 da classe")
    limpar_eixos(ax, grade="both")
    destaques = pd.concat([por_classe.nsmallest(3, "F1"),
                           por_classe.nlargest(2, "Suporte")])
    for _, linha in destaques.iterrows():
        ax.annotate(linha["Tema"], (linha["Suporte"], linha["F1"]),
                    textcoords="offset points", xytext=(6, -3),
                    fontsize=7, color=COR_SECUNDARIA)
    salvar(fig, "fig_f1_vs_suporte")

    # Matriz de confusão normalizada por linha (classe verdadeira)
    mc = confusion_matrix(y_test, y_pred, labels=classes, normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(mc, cmap=CMAP_SEQ, vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=6)
    ax.set_yticks(range(len(classes)), classes, fontsize=6)
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe verdadeira")
    cbar = fig.colorbar(im, ax=ax, shrink=0.7)
    cbar.set_label("Fração da classe verdadeira", color=COR_SECUNDARIA)
    cbar.outline.set_visible(False)
    salvar(fig, "fig_matriz_confusao")

    # Pares mais confundidos (fora da diagonal), para discussão no texto
    fora = [(classes[i], classes[j], mc[i, j])
            for i in range(len(classes)) for j in range(len(classes))
            if i != j and mc[i, j] > 0]
    fora.sort(key=lambda t: -t[2])
    salvar_tabela(pd.DataFrame(fora[:15], columns=[
        "Classe verdadeira", "Classe prevista", "Fração da verdadeira"]),
        "tab_confusoes_frequentes")


# ------------------------------------------------------------- triagem/BERT ---

def figura_triagem():
    """Parse da varredura de limiares do relatorio_triagem.txt (se atual)."""
    if not esta_atualizado(ARQUIVO_TRIAGEM):
        print("AVISO: triagem/relatorio_triagem.txt ausente ou anterior ao "
              "dataset atual -- re-rode calibrar_limiar.py e avaliar_triagem.py "
              "(exige modelo_transformer/ retreinado); seção de triagem pulada.")
        return
    with open(ARQUIVO_TRIAGEM, encoding="utf-8") as f:
        texto = f.read()
    linhas = re.findall(
        r"^\s+([\d.]+) \|\s+([\d.]+)% \|\s+([\d.]+) \|\s+([\d.]+)",
        texto, re.MULTILINE)
    if not linhas:
        print("AVISO: varredura de limiares não encontrada no relatório de triagem.")
        return
    dados = pd.DataFrame(linhas, columns=["limiar", "escalados", "acuracia", "f1"]
                         ).astype(float)
    calibrado = float(re.search(r"limiar calibrado: ([\d.]+)", texto).group(1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.6), sharex=True)
    ax1.plot(dados["limiar"], dados["acuracia"], color=CORES_MODELOS[0], lw=2)
    ax1.plot(dados["limiar"], dados["f1"], color=CORES_MODELOS[1], lw=2)
    ax1.text(dados["limiar"].iloc[-1], dados["acuracia"].iloc[-1], "  acurácia",
             va="center", fontsize=8, color=CORES_MODELOS[0])
    ax1.text(dados["limiar"].iloc[-1], dados["f1"].iloc[-1], "  F1-macro",
             va="center", fontsize=8, color=CORES_MODELOS[1])
    ax1.axvline(calibrado, color=COR_MUTED, lw=1, ls=":")
    ax1.set_xlabel("Limiar de margem")
    ax1.set_ylabel("Métrica no teste")
    limpar_eixos(ax1, grade="y")

    ax2.plot(dados["limiar"], dados["escalados"], color=CORES_MODELOS[0], lw=2)
    ax2.axvline(calibrado, color=COR_MUTED, lw=1, ls=":")
    ax2.set_xlabel("Limiar de margem")
    ax2.set_ylabel("Casos escalados ao árbitro (%)")
    limpar_eixos(ax2, grade="y")
    fig.tight_layout()
    salvar(fig, "fig_sensibilidade_limiar")

    # Tabela-resumo dos três sistemas, extraída do mesmo relatório
    m = re.search(r"SVM sozinho: acurácia ([\d.]+) \| F1-macro ([\d.]+)", texto)
    t = re.search(r"Triagem: acurácia ([\d.]+) \| F1-macro ([\d.]+)", texto)
    b = re.search(r"BERT sozinho, do relatório: ([\d.]+) / ([\d.]+)", texto)
    if m and t and b:
        salvar_tabela(pd.DataFrame({
            "Sistema": ["LinearSVC (TF-IDF)", "BERTimbau", "Triagem (SVM + árbitro BERT)"],
            "Acurácia": [float(m.group(1)), float(b.group(1)), float(t.group(1))],
            "F1-macro": [float(m.group(2)), float(b.group(2)), float(t.group(2))],
        }), "tab_comparacao_sistemas")


def main():
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(DIRETORIO_SAIDA, exist_ok=True)

    df = pd.read_csv(ARQUIVO_DATASET)
    print(f"Dataset: {len(df)} linhas. Gerando artefatos em {DIRETORIO_SAIDA}\n")

    figuras_dataset(df)
    figura_cv()
    avaliacao_teste(df)
    figura_triagem()
    print("\nConcluído.")


if __name__ == "__main__":
    main()
