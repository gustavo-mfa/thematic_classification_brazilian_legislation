"""
Treina classificadores de tema a partir da ementa, sobre o dataset curado
gerado por build_dataset.py (dataset_temas_camara.csv).

Metodologia:
 - Texto de entrada: ementa concatenada com ementa_detalhada (quando existir e
   for diferente). Vetorização TF-IDF com uni+bigramas, minúsculas e remoção de
   acentos -- representação clássica e forte para texto curto em português sem
   depender de modelos pesados.
 - Candidatos comparados por validação cruzada estratificada (5 folds, F1-macro)
   no conjunto de treino:
     * LinearSVC            -- SVM linear, estado-da-arte clássico p/ TF-IDF
     * LogisticRegression   -- calibrada, fornece probabilidades
     * ComplementNB         -- Naive Bayes ajustado p/ classes desbalanceadas
   F1-macro é a métrica de seleção porque as classes são muito desbalanceadas
   (Saúde ~15% vs Direito Constitucional <0,2%) e acurácia pura premiaria
   ignorar as classes raras.
 - O melhor candidato é re-treinado em todo o treino e avaliado uma única vez
   no teste (split estratificado 80/20), gerando o classification_report.
 - Classes com menos exemplos que --min-por-classe (padrão 20) são descartadas:
   com um punhado de exemplos não há como treinar nem validar de forma honesta.

Saídas (no diretório deste script):
 - modelo_tema.joblib      -- pipeline sklearn completo (vetorizador + modelo)
 - training_report.txt     -- comparação de CV + relatório final por classe
"""
import argparse
import os
import sys

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

DIRETORIO = os.path.dirname(os.path.abspath(__file__))
ARQUIVO_DATASET = os.path.join(DIRETORIO, "dataset_temas_camara.csv")
ARQUIVO_MODELO = os.path.join(DIRETORIO, "modelo_tema.joblib")
ARQUIVO_RELATORIO = os.path.join(DIRETORIO, "training_report.txt")

SEMENTE = 42


def montar_texto(df):
    """ementa + ementa_detalhada (quando agrega informação nova)."""
    ementa = df["ementa"].fillna("").str.strip()
    detalhada = df["ementa_detalhada"].fillna("").str.strip()
    usar_detalhada = (detalhada != "") & (detalhada != ementa)
    return (ementa + " " + detalhada.where(usar_detalhada, "")).str.strip()


def fazer_vetorizador():
    return TfidfVectorizer(
        strip_accents="unicode",
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )


def candidatos():
    return {
        "LinearSVC": LinearSVC(class_weight="balanced", random_state=SEMENTE),
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=SEMENTE
        ),
        "ComplementNB": ComplementNB(),
    }


def treinar(min_por_classe, cv_folds):
    log = []

    def registrar(msg=""):
        print(msg)
        log.append(str(msg))

    df = pd.read_csv(ARQUIVO_DATASET)
    df["texto"] = montar_texto(df)
    df = df[df["texto"] != ""]

    contagem = df["tema"].value_counts()
    classes_validas = contagem[contagem >= min_por_classe].index
    descartadas = contagem[contagem < min_por_classe]
    df = df[df["tema"].isin(classes_validas)]

    registrar(f"Dataset: {len(df)} exemplos, {len(classes_validas)} classes.")
    if len(descartadas):
        registrar(f"Classes descartadas (< {min_por_classe} exemplos): "
                  f"{dict(descartadas)}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["texto"], df["tema"], test_size=0.2, stratify=df["tema"], random_state=SEMENTE
    )
    registrar(f"Treino: {len(X_train)} | Teste: {len(X_test)}")
    registrar()

    # Comparação por validação cruzada no treino
    registrar(f"=== Validação cruzada ({cv_folds} folds, F1-macro) ===")
    resultados = {}
    for nome, modelo in candidatos().items():
        pipe = Pipeline([("tfidf", fazer_vetorizador()), ("clf", modelo)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv_folds,
                                 scoring="f1_macro", n_jobs=-1)
        resultados[nome] = scores.mean()
        registrar(f"{nome:20s} F1-macro = {scores.mean():.4f} (+/- {scores.std():.4f})")

    melhor_nome = max(resultados, key=resultados.get)
    registrar(f"\nMelhor candidato: {melhor_nome}")

    # Re-treina o vencedor em todo o treino e avalia no teste
    pipeline_final = Pipeline([
        ("tfidf", fazer_vetorizador()),
        ("clf", candidatos()[melhor_nome]),
    ])
    pipeline_final.fit(X_train, y_train)
    y_pred = pipeline_final.predict(X_test)

    registrar()
    registrar("=== Avaliação no conjunto de teste ===")
    registrar(f"Acurácia: {accuracy_score(y_test, y_pred):.4f}")
    registrar(f"F1-macro: {f1_score(y_test, y_pred, average='macro'):.4f}")
    registrar(f"F1-ponderado: {f1_score(y_test, y_pred, average='weighted'):.4f}")
    registrar()
    registrar(classification_report(y_test, y_pred, digits=3, zero_division=0))

    joblib.dump(pipeline_final, ARQUIVO_MODELO)
    registrar(f"Modelo salvo em {ARQUIVO_MODELO}")

    with open(ARQUIVO_RELATORIO, "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print(f"Relatório salvo em {ARQUIVO_RELATORIO}")


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Treina o classificador ementa -> tema.")
    parser.add_argument("--min-por-classe", type=int, default=20,
                        help="Descarta temas com menos exemplos que isso (padrão: 20).")
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()
    treinar(args.min_por_classe, args.cv_folds)
