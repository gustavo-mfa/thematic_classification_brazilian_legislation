"""
Módulo compartilhado da pipeline (ex-v4_revised).

Toda constante que afeta reprodutibilidade (semente, tamanho do teste, filtro
de classes raras) e toda função que precisa ser IDÊNTICA entre os estágios
(montagem do texto de entrada, split treino/teste, normalização) vive aqui e
somente aqui. Na v2 essas funções eram copiadas em 4 arquivos com comentários
"manter em sincronia" -- um risco real de divergência silenciosa que
invalidaria a comparabilidade entre SVM, BERT e triagem. Na v4 a sincronia é
estrutural: só existe uma implementação.
"""
import hashlib
import json
import os
import re
import sys
import unicodedata

import pandas as pd

DIR_V4 = os.path.dirname(os.path.abspath(__file__))
RAIZ_REPO = os.path.dirname(DIR_V4)

# Entrada bruta compartilhada entre as versões (cache de downloads da Câmara).
DIR_DADOS_BRUTOS = os.path.join(RAIZ_REPO, "dados_camara")

# Todas as saídas ficam DENTRO de pipeline/.
DIR_DATA = os.path.join(DIR_V4, "data")          # dataset curado + proveniência
DIR_OUTPUTS = os.path.join(DIR_V4, "outputs")    # modelos, relatórios, métricas

ARQUIVO_DATASET = os.path.join(DIR_DATA, "dataset_temas_v4.csv")
ARQUIVO_PROVENIENCIA = os.path.join(DIR_DATA, "provenance.json")

SEMENTE = 42          # única semente do projeto (split, CV, modelos)
TEST_SIZE = 0.2       # split estratificado 80/20
MIN_POR_CLASSE = 20   # guarda-corpo: descarta classes com menos exemplos que isso
MAX_TOKENS = 256      # comprimento máximo usado no fine-tune do transformer
ANO_CORTE_TEMPORAL = 2021  # split temporal: treino ano <= corte, teste ano > corte


def configurar_stdout():
    """Console do Windows pode não estar em UTF-8; evita UnicodeEncodeError."""
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def normalizar_texto(s):
    """Forma canônica p/ deduplicação e casamento de padrões:
    sem acentos, minúsculas, espaços colapsados."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", s).strip().lower()


def sha256_arquivo(path, bloco=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            dados = f.read(bloco)
            if not dados:
                break
            h.update(dados)
    return h.hexdigest()


def montar_texto(df):
    """Texto de entrada do classificador: ementa + ementa_detalhada quando a
    detalhada existe e agrega conteúdo novo (não é cópia da ementa)."""
    ementa = df["ementa"].fillna("").str.strip()
    detalhada = df["ementa_detalhada"].fillna("").str.strip()
    usar_detalhada = (detalhada != "") & (detalhada != ementa)
    return (ementa + " " + detalhada.where(usar_detalhada, "")).str.strip()


def carregar_dataset(min_por_classe=MIN_POR_CLASSE):
    """Carrega o dataset curado e aplica o filtro de classes raras.
    Retorna o DataFrame com a coluna `texto` já montada."""
    if not os.path.exists(ARQUIVO_DATASET):
        sys.exit(f"Dataset não encontrado em {ARQUIVO_DATASET}. Rode build_dataset.py antes.")
    df = pd.read_csv(ARQUIVO_DATASET)
    df["texto"] = montar_texto(df)
    df = df[df["texto"] != ""]

    contagem = df["tema"].value_counts()
    df = df[df["tema"].isin(contagem[contagem >= min_por_classe].index)]
    return df.reset_index(drop=True)


def carregar_splits(min_por_classe=MIN_POR_CLASSE):
    """O ÚNICO split treino/teste do projeto (estratificado, semente fixa).
    SVM, transformer e triagem chamam esta função, portanto avaliam
    exatamente o mesmo conjunto de teste."""
    from sklearn.model_selection import train_test_split

    df = carregar_dataset(min_por_classe)
    return train_test_split(
        df["texto"], df["tema"],
        test_size=TEST_SIZE, stratify=df["tema"], random_state=SEMENTE,
    )


def carregar_splits_temporais(min_por_classe=MIN_POR_CLASSE, ano_corte=ANO_CORTE_TEMPORAL):
    """Split TEMPORAL: treina no passado (ano <= corte), testa no futuro
    (ano > corte) -- simula o uso real de triar proposições recém-apresentadas
    e evita vazamento futuro->passado do split aleatório.

    Linhas sem ano (746 substitutivos SBT) são descartadas aqui: não têm a
    variável do split. O filtro de classes raras é o MESMO do split aleatório
    (aplicado sobre o dataset completo), então o conjunto de rótulos é
    idêntico entre os dois protocolos. Retorna na mesma ordem de
    carregar_splits: X_train, X_test, y_train, y_test."""
    df = carregar_dataset(min_por_classe)
    df = df[df["ano"].notna()]
    treino = df[df["ano"] <= ano_corte]
    teste = df[df["ano"] > ano_corte]
    return treino["texto"], teste["texto"], treino["tema"], teste["tema"]


def info_ambiente():
    """Versões relevantes p/ proveniência. Inclui as dependências opcionais
    (torch/transformers p/ o BERT e a triagem; matplotlib p/ as figuras):
    ficam None quando ausentes, mas são registradas quando o artefato foi
    gerado com elas -- fecha a lacuna de proveniência dos artefatos BERT."""
    import platform

    info = {"python": platform.python_version()}
    for mod in ("pandas", "numpy", "sklearn", "joblib", "requests",
                "torch", "transformers", "matplotlib"):
        try:
            info[mod] = __import__(mod).__version__
        except ImportError:
            info[mod] = None
    return info


def salvar_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
