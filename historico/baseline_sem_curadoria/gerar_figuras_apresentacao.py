"""
Gera as 6 figuras NOVAS sugeridas no roteiro apresentacao.md (as que ainda não
existiam em paper_assets/). Mantém a MESMA identidade visual de
gerar_figuras_paper.py (paleta, fontes, grades hairline, saída .png 300 dpi + .pdf).

Figuras produzidas em paper_assets/:
 1. fig_evolucao_abordagens   -- linha do tempo v0 -> v1 -> v2 (slide 3)
 2. fig_arquitetura           -- pipeline de 4 etapas + artefatos (slide 5)
 3. fig_fluxo_triagem         -- fluxograma da triagem em dois estágios (slide 16)
 4. fig_comparacao_sistemas   -- barras SVM x BERT x Triagem (slides 15/18)
 5. fig_kpis_globais          -- cartões de KPI do teste (slide 10)
 6. fig_demo_terminal         -- mock de terminal com predições reais (slide 20)

Nenhum treino é executado. As figuras 3/6 usam saídas reais do modelo já
verificadas; as demais são diagramas/estatísticas fixas do relatório.

Uso:  python gerar_figuras_apresentacao.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

DIRETORIO = os.path.dirname(os.path.abspath(__file__))
DIRETORIO_SAIDA = os.path.join(DIRETORIO, "paper_assets")

# --- Identidade visual (idêntica a gerar_figuras_paper.py) ---
COR_SERIE = "#2a78d6"       # azul, série única
CORES_MODELOS = ["#2a78d6", "#1baf7a", "#eda100"]  # SVM, BERT, (acento)
COR_ACENTO = "#1baf7a"      # verde -> destaque da triagem (o "vencedor")
COR_TINTA = "#0b0b0b"
COR_SECUNDARIA = "#52514e"
COR_MUTED = "#898781"
COR_GRADE = "#e1e0d9"
COR_EIXO = "#c3c2b7"
COR_CARD = "#f4f3ee"        # preenchimento suave de caixas
COR_CARD_BORDA = "#d9d8cf"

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


def salvar(fig, nome):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(DIRETORIO_SAIDA, f"{nome}.{ext}"),
                    dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"  figura: {nome}.png / .pdf")


def caixa(ax, x, y, w, h, texto, *, fc=COR_CARD, ec=COR_CARD_BORDA, lw=1.2,
          fontsize=9, cor_texto=COR_TINTA, negrito=False, rounding=0.02, va="center"):
    """Retângulo arredondado com texto centralizado. Coordenadas de dados (0..1)."""
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle=f"round,pad=0,rounding_size={rounding}",
        linewidth=lw, edgecolor=ec, facecolor=fc, mutation_aspect=0.6,
    )
    ax.add_patch(box)
    ax.text(x, y, texto, ha="center", va=va, fontsize=fontsize,
            color=cor_texto, fontweight="bold" if negrito else "normal",
            linespacing=1.35, zorder=5)
    return box


def seta(ax, xy_de, xy_para, *, cor=COR_SECUNDARIA, lw=1.6, estilo="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(
        xy_de, xy_para, arrowstyle=estilo, mutation_scale=14,
        linewidth=lw, color=cor, shrinkA=2, shrinkB=2,
        connectionstyle=f"arc3,rad={rad}", zorder=4,
    ))


def eixo_limpo(figsize):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


# --------------------------------------------------- 1. evolução das abordagens ---

def fig_evolucao():
    fig, ax = eixo_limpo((11, 4.0))
    estagios = [
        ("v0", "Partir do projeto\ne rastrear até a lei",
         "Rótulo: tema curado da Câmara.\nCasar projeto → lei falha;\ntexto integral raro.", "✗", COR_CARD, COR_CARD_BORDA),
        ("v1", "Enumerar leis direto\ndo LexML / Senado",
         "Texto integral resolvido (~85%).\nRótulo: indexação livre com\n>2000 termos multi-rótulo.", "✗", COR_CARD, COR_CARD_BORDA),
        ("v2", "Tema curado da Câmara\n+ ementa + etapa de ML",
         "~31 classes bem definidas.\nEntrada = ementa.\n~117 mil exemplos.", "✓", "#e9f5ee", COR_ACENTO),
    ]
    xs = [0.17, 0.5, 0.83]
    w, h, yc = 0.27, 0.60, 0.50
    for (xc, (tag, titulo, desc, marca, fc, ec)) in zip(xs, estagios):
        destaque = tag == "v2"
        # cartão
        caixa(ax, xc, yc, w, h, "", fc=fc, ec=ec, lw=2.2 if destaque else 1.3,
              rounding=0.03)
        # tag grande
        ax.text(xc, yc + h / 2 - 0.075, tag, ha="center", va="center",
                fontsize=20, fontweight="bold",
                color=COR_ACENTO if destaque else COR_MUTED)
        # título
        ax.text(xc, yc + 0.075, titulo, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=COR_TINTA, linespacing=1.3)
        # descrição
        ax.text(xc, yc - 0.135, desc, ha="center", va="center",
                fontsize=8.3, color=COR_SECUNDARIA, linespacing=1.4)
        # marca de veredito
        cor_marca = COR_ACENTO if marca == "✓" else "#c0504d"
        ax.text(xc + w / 2 - 0.028, yc - h / 2 + 0.055, marca, ha="center",
                va="center", fontsize=15, fontweight="bold", color=cor_marca)
    seta(ax, (xs[0] + w / 2, yc), (xs[1] - w / 2, yc))
    seta(ax, (xs[1] + w / 2, yc), (xs[2] - w / 2, yc))
    ax.text(0.5, 0.95, "Iteração de pesquisa: cada versão corrige a falha da anterior",
            ha="center", va="center", fontsize=10, color=COR_MUTED)
    salvar(fig, "fig_evolucao_abordagens")


# ------------------------------------------------------------- 2. arquitetura ---

def fig_arquitetura():
    fig, ax = eixo_limpo((11.5, 3.4))
    etapas = [
        ("1. Dados", "build_dataset.py", "Dados abertos da Câmara\n(CSVs anuais, cache, retry)",
         "dataset_temas_camara.csv", COR_SERIE),
        ("2. Baseline", "train_classifier.py", "TF-IDF + LinearSVC\n(seleção por CV)",
         "modelo_tema.joblib", COR_SERIE),
        ("3. Transformer", "finetune_transformer.py", "Fine-tune do BERTimbau\n(GPU / Colab)",
         "modelo_transformer/", CORES_MODELOS[1]),
        ("4. Triagem", "triagem/", "SVM + árbitro BERT\n(dois estágios)",
         "limiar + relatório", COR_ACENTO),
    ]
    xs = np.linspace(0.135, 0.865, 4)
    w, h, yc = 0.20, 0.52, 0.56
    for xc, (tag, script, desc, artefato, cor) in zip(xs, etapas):
        caixa(ax, xc, yc, w, h, "", fc=COR_CARD, ec=cor, lw=2.0, rounding=0.035)
        ax.text(xc, yc + h / 2 - 0.07, tag, ha="center", va="center",
                fontsize=11, fontweight="bold", color=cor)
        ax.text(xc, yc + 0.04, script, ha="center", va="center", fontsize=8.5,
                fontweight="bold", color=COR_TINTA, family="monospace")
        ax.text(xc, yc - 0.10, desc, ha="center", va="center", fontsize=8.2,
                color=COR_SECUNDARIA, linespacing=1.35)
        # artefato gerado, abaixo
        ax.text(xc, yc - h / 2 - 0.10, "gera:", ha="center", va="center",
                fontsize=7.5, color=COR_MUTED, style="italic")
        ax.text(xc, yc - h / 2 - 0.185, artefato, ha="center", va="center",
                fontsize=8, color=cor, family="monospace", fontweight="bold")
    for i in range(3):
        seta(ax, (xs[i] + w / 2, yc), (xs[i + 1] - w / 2, yc))
    ax.text(0.5, 0.97, "Pipeline reprodutível — mesma semente (42) e mesmo split de teste em todas as etapas",
            ha="center", va="center", fontsize=9.5, color=COR_MUTED)
    salvar(fig, "fig_arquitetura")


# --------------------------------------------------------- 3. fluxo da triagem ---

def losango(ax, x, y, w, h, texto, *, fc="#fdf3dc", ec=CORES_MODELOS[2], lw=1.8,
            fontsize=8.6):
    pts = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec,
                         linewidth=lw, zorder=3))
    ax.text(x, y, texto, ha="center", va="center", fontsize=fontsize,
            fontweight="bold", color=COR_TINTA, linespacing=1.3, zorder=5)


def fig_fluxo_triagem():
    fig, ax = eixo_limpo((10.5, 5.2))
    # coluna central: ementa -> SVM -> losango
    x0 = 0.28
    caixa(ax, x0, 0.86, 0.24, 0.13, "Ementa", fc="white", ec=COR_MUTED,
          lw=1.3, fontsize=10, negrito=True)
    caixa(ax, x0, 0.63, 0.30, 0.15,
          "SVM (TF-IDF)\ncalcula predição + margem",
          fc=COR_CARD, ec=COR_SERIE, lw=2.0, fontsize=9)
    losango(ax, x0, 0.37, 0.30, 0.20, "margem ≥ 0,75 ?")
    seta(ax, (x0, 0.795), (x0, 0.705))
    seta(ax, (x0, 0.555), (x0, 0.47))

    # ramo SIM -> direita/baixo: resposta do SVM
    x_svm = 0.72
    caixa(ax, x_svm, 0.37, 0.34, 0.15,
          "Resposta do SVM\n(caso confiante)",
          fc="#eaf1fb", ec=COR_SERIE, lw=2.0, fontsize=9.2, negrito=True)
    seta(ax, (x0 + 0.15, 0.37), (x_svm - 0.17, 0.37), cor=COR_SERIE)
    ax.text((x0 + 0.15 + x_svm - 0.17) / 2, 0.405, "SIM  ·  ~79%",
            ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=COR_SERIE)

    # ramo NÃO -> baixo: árbitro BERT
    caixa(ax, x0, 0.135, 0.42, 0.15,
          "BERT arbitra entre os TOP-3 do SVM",
          fc="#e9f5ee", ec=COR_ACENTO, lw=2.0, fontsize=9.2, negrito=True)
    seta(ax, (x0, 0.27), (x0, 0.21), cor=COR_ACENTO)
    ax.text(x0 + 0.02, 0.24, "NÃO  ·  ~21% (ambíguo)", ha="left", va="center",
            fontsize=8.6, fontweight="bold", color=COR_ACENTO)
    # árbitro -> resposta final (sobe para a caixa azul-clara à direita? não; nova caixa)
    caixa(ax, x_svm, 0.135, 0.34, 0.15, "Resposta final\n(arbitrada)",
          fc="#e9f5ee", ec=COR_ACENTO, lw=2.0, fontsize=9.2, negrito=True)
    seta(ax, (x0 + 0.21, 0.135), (x_svm - 0.17, 0.135), cor=COR_ACENTO)

    ax.text(0.5, 0.97,
            "Triagem em dois estágios: SVM decide sozinho; só o caso ambíguo paga o BERT",
            ha="center", va="center", fontsize=10, color=COR_MUTED)
    salvar(fig, "fig_fluxo_triagem")


# ------------------------------------------------ 4. comparação de sistemas ---

def fig_comparacao_sistemas():
    sistemas = ["LinearSVC\n(TF-IDF)", "BERTimbau", "Triagem\n(SVM + BERT)"]
    acuracia = [0.8679, 0.867, 0.875]
    f1macro = [0.7871, 0.795, 0.8012]
    cores = [COR_SERIE, CORES_MODELOS[2], COR_ACENTO]  # azul / âmbar / verde: 3 cores distintas

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    grupos = np.arange(2)  # Acurácia, F1-macro
    larg = 0.26
    dados = list(zip(acuracia, f1macro))
    for i, (nome, cor) in enumerate(zip(sistemas, cores)):
        vals = [acuracia[i], f1macro[i]]
        pos = grupos + (i - 1) * larg
        barras = ax.bar(pos, vals, larg, label=nome, color=cor,
                        edgecolor="white", linewidth=0.8,
                        zorder=3)
        for p, v in zip(pos, vals):
            ax.text(p, v + 0.002, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=8.2, color=COR_SECUNDARIA, fontweight="bold")
    ax.set_xticks(grupos, ["Acurácia", "F1-macro"])
    ax.set_ylim(0.70, 0.90)
    ax.set_ylabel("Métrica no conjunto de teste (23.385 ex.)")
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.grid(axis="y", linewidth=0.6, color=COR_GRADE)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.6, loc="upper center",
              ncol=3, bbox_to_anchor=(0.5, 1.12))
    ax.text(0.5, -0.16, "Eixo Y iniciado em 0,70 para destacar as diferenças",
            transform=ax.transAxes, ha="center", fontsize=7.5,
            color=COR_MUTED, style="italic")
    salvar(fig, "fig_comparacao_sistemas")


# -------------------------------------------------------- 5. cartões de KPI ---

def fig_kpis():
    fig, ax = eixo_limpo((11, 2.6))
    cards = [
        ("Acurácia", "0,868", COR_SERIE),
        ("F1-macro", "0,787", COR_SERIE),
        ("F1-ponderado", "0,868", COR_SERIE),
        ("Exemplos de teste", "23.385", COR_MUTED),
    ]
    xs = np.linspace(0.13, 0.87, 4)
    w, h, yc = 0.205, 0.66, 0.48
    for xc, (rotulo, valor, cor) in zip(xs, cards):
        caixa(ax, xc, yc, w, h, "", fc=COR_CARD, ec=COR_CARD_BORDA, lw=1.3,
              rounding=0.04)
        ax.text(xc, yc + 0.11, valor, ha="center", va="center", fontsize=27,
                fontweight="bold", color=cor)
        ax.text(xc, yc - 0.19, rotulo, ha="center", va="center", fontsize=10,
                color=COR_SECUNDARIA)
    ax.text(0.5, 0.94, "LinearSVC no conjunto de teste — avaliação única, split nunca visto",
            ha="center", va="center", fontsize=9.5, color=COR_MUTED)
    salvar(fig, "fig_kpis_globais")


# ---------------------------------------------------- 6. mock de terminal ---

def fig_demo_terminal():
    """Terminal estilizado com predições REAIS do modelo (verificadas)."""
    fig = plt.figure(figsize=(10.5, 4.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # painel escuro
    painel = FancyBboxPatch((0.02, 0.04), 0.96, 0.92,
                            boxstyle="round,pad=0,rounding_size=0.02",
                            facecolor="#1b1d23", edgecolor="#33363f", linewidth=1.5)
    ax.add_patch(painel)
    # "semáforo" da janela
    for i, c in enumerate(["#ff5f57", "#febc2e", "#28c840"]):
        ax.add_patch(plt.Circle((0.06 + i * 0.028, 0.90), 0.010, color=c))
    ax.text(0.5, 0.90, "predict_tema.py", ha="center", va="center",
            fontsize=9, color="#8b8f9a", family="monospace")

    verde, azul, amar, cinza, branco = "#5ad17a", "#5aa9f0", "#f0c65a", "#8b8f9a", "#e6e6e6"
    linhas = [
        ("$ python predict_tema.py \"...estelionato por meio eletrônico\"", verde),
        ("  Tema previsto:  Direito Penal e Processual Penal", branco),
        ("  Top-3:   1.301  Direito Penal e Processual Penal", cinza),
        ("          -0.800  Política, Partidos e Eleições", cinza),
        ("          -0.939  Processo Legislativo e Atuação Parlamentar", cinza),
        ("  margem = 2.10  ≥ 0.75  →  ACEITO pelo SVM", azul),
        ("", branco),
        ("$ python predict_tema.py \"...saúde bucal nas escolas públicas\"", verde),
        ("  Tema previsto:  Educação", branco),
        ("  Top-3:   0.516  Educação", cinza),
        ("          -0.134  Saúde", cinza),
        ("          -1.107  Cidades e Desenvolvimento Urbano", cinza),
        ("  margem = 0.65  < 0.75  →  ESCALADO ao árbitro BERT", amar),
    ]
    y = 0.82
    for texto, cor in linhas:
        ax.text(0.055, y, texto, ha="left", va="center", fontsize=9.2,
                color=cor, family="monospace")
        y -= 0.060
    salvar(fig, "fig_demo_terminal")


def main():
    os.makedirs(DIRETORIO_SAIDA, exist_ok=True)
    print(f"Gerando 6 figuras da apresentação em {DIRETORIO_SAIDA}\n")
    fig_evolucao()
    fig_arquitetura()
    fig_fluxo_triagem()
    fig_comparacao_sistemas()
    fig_kpis()
    fig_demo_terminal()
    print("\nConcluído.")


if __name__ == "__main__":
    main()
