"""
Estágio 2 da pipeline: treina o classificador ementa -> tema sobre
o dataset curado (data/dataset_temas_v4.csv).

Metodologia (idêntica em espírito à v2, com correções):
 - Texto de entrada, filtro de classes raras e split 80/20 estratificado vêm
   de comum.py (uma única implementação compartilhada com o transformer e a
   triagem -- o teste é o mesmo para todos os modelos).
 - TF-IDF (uni+bigramas, sem acentos, sublinear_tf, min_df=2) alimentando três
   baselines clássicos fortes: LinearSVC, LogisticRegression, ComplementNB.
 - Seleção por validação cruzada estratificada COM EMBARALHAMENTO
   (StratifiedKFold(shuffle=True, random_state=42)) no treino, métrica
   F1-macro. Correção sobre a v2: o KFold sem shuffle herdava a ordenação
   temporal do CSV (concatenado por ano), criando folds com viés temporal.
 - F1-macro como métrica de seleção porque as classes seguem desbalanceadas
   (deliberadamente não igualamos as classes por undersampling; o
   desbalanceamento restante é real e tratado por class_weight).
 - O vencedor é re-treinado no treino completo e avaliado UMA vez no teste.

Saídas (em outputs/):
 - modelo_tema.joblib       -- pipeline sklearn completo (vetorizador + modelo)
 - training_report.txt      -- CV, métricas de teste, relatório por classe,
                               pares de temas mais confundidos
 - matriz_confusao.csv      -- matriz de confusão completa do teste
 - metadados_modelo.json    -- proveniência do modelo: SHA-256 do dataset,
                               parâmetros, versões, semente e métricas
"""
import argparse
import datetime
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from comum import (
    ARQUIVO_DATASET, DIR_OUTPUTS, MIN_POR_CLASSE, SEMENTE, TEST_SIZE,
    carregar_dataset, configurar_stdout, info_ambiente, salvar_json,
    sha256_arquivo,
)

ARQUIVO_MODELO = os.path.join(DIR_OUTPUTS, "modelo_tema.joblib")
ARQUIVO_RELATORIO = os.path.join(DIR_OUTPUTS, "training_report.txt")
ARQUIVO_CONFUSAO = os.path.join(DIR_OUTPUTS, "matriz_confusao.csv")
ARQUIVO_METADADOS = os.path.join(DIR_OUTPUTS, "metadados_modelo.json")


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


def fazer_pipeline(nome):
    """Pipeline completo de um candidato -- reutilizado pela triagem para
    recalibrar margens sem replicar hiperparâmetros à mão."""
    return Pipeline([("tfidf", fazer_vetorizador()), ("clf", candidatos()[nome])])


def pares_mais_confundidos(cm, classes, top=15):
    """Pares (verdadeiro, previsto) fora da diagonal com mais erros."""
    fora = cm.copy()
    np.fill_diagonal(fora, 0)
    pares = []
    for i, j in zip(*np.unravel_index(np.argsort(fora, axis=None)[::-1][:top], fora.shape)):
        if fora[i, j] > 0:
            pares.append((classes[i], classes[j], int(fora[i, j])))
    return pares


def treinar(min_por_classe, cv_folds):
    log = []

    def registrar(msg=""):
        print(msg)
        log.append(str(msg))

    os.makedirs(DIR_OUTPUTS, exist_ok=True)

    df = carregar_dataset(min_por_classe)
    distribuicao = df["tema"].value_counts()
    registrar(f"Dataset: {len(df)} exemplos, {distribuicao.size} classes "
              f"(SHA-256 {sha256_arquivo(ARQUIVO_DATASET)[:12]}...).")
    registrar(f"Classe majoritária: {distribuicao.index[0]} ({distribuicao.iloc[0]}); "
              f"minoritária: {distribuicao.index[-1]} ({distribuicao.iloc[-1]}); "
              f"razão {distribuicao.iloc[0] / distribuicao.iloc[-1]:.1f}x.")

    X_train, X_test, y_train, y_test = train_test_split(
        df["texto"], df["tema"], test_size=TEST_SIZE, stratify=df["tema"],
        random_state=SEMENTE,
    )
    registrar(f"Treino: {len(X_train)} | Teste: {len(X_test)} "
              f"(estratificado, semente {SEMENTE})")
    registrar()

    # Comparação por validação cruzada no treino (folds embaralhados)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=SEMENTE)
    registrar(f"=== Validação cruzada ({cv_folds} folds estratificados "
              f"embaralhados, F1-macro) ===")
    resultados_cv = {}
    for nome in candidatos():
        scores = cross_val_score(fazer_pipeline(nome), X_train, y_train,
                                 cv=cv, scoring="f1_macro", n_jobs=-1)
        resultados_cv[nome] = {"media": float(scores.mean()), "desvio": float(scores.std())}
        registrar(f"{nome:20s} F1-macro = {scores.mean():.4f} (+/- {scores.std():.4f})")

    melhor_nome = max(resultados_cv, key=lambda n: resultados_cv[n]["media"])
    registrar(f"\nMelhor candidato: {melhor_nome}")

    # Re-treina o vencedor em todo o treino e avalia no teste (uma única vez)
    pipeline_final = fazer_pipeline(melhor_nome)
    pipeline_final.fit(X_train, y_train)
    y_pred = pipeline_final.predict(X_test)

    metricas = {
        "acuracia": float(accuracy_score(y_test, y_pred)),
        "acuracia_balanceada": float(balanced_accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "f1_ponderado": float(f1_score(y_test, y_pred, average="weighted")),
    }
    registrar()
    registrar("=== Avaliação no conjunto de teste ===")
    registrar(f"Acurácia:             {metricas['acuracia']:.4f}")
    registrar(f"Acurácia balanceada:  {metricas['acuracia_balanceada']:.4f}")
    registrar(f"F1-macro:             {metricas['f1_macro']:.4f}")
    registrar(f"F1-ponderado:         {metricas['f1_ponderado']:.4f}")
    registrar()
    registrar(classification_report(y_test, y_pred, digits=3, zero_division=0))

    # Matriz de confusão + pares mais confundidos
    classes = sorted(df["tema"].unique())
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(
        ARQUIVO_CONFUSAO, encoding="utf-8")
    registrar("=== Pares (verdadeiro -> previsto) mais confundidos ===")
    for verdadeiro, previsto, n in pares_mais_confundidos(cm, classes):
        registrar(f"  {n:4d}  {verdadeiro}  ->  {previsto}")
    registrar(f"\nMatriz de confusão completa em {ARQUIVO_CONFUSAO}")

    joblib.dump(pipeline_final, ARQUIVO_MODELO)
    registrar(f"Modelo salvo em {ARQUIVO_MODELO}")

    salvar_json({
        "gerado_em": datetime.datetime.now().isoformat(timespec="seconds"),
        "script": "pipeline/train_classifier.py",
        "dataset": {
            "arquivo": os.path.basename(ARQUIVO_DATASET),
            "sha256": sha256_arquivo(ARQUIVO_DATASET),
            "exemplos_usados": int(len(df)),
            "classes": int(distribuicao.size),
        },
        "parametros": {
            "min_por_classe": min_por_classe,
            "test_size": TEST_SIZE,
            "semente": SEMENTE,
            "cv_folds": cv_folds,
            "vetorizador": "TfidfVectorizer(1-2gram, strip_accents, sublinear_tf, min_df=2)",
        },
        "validacao_cruzada_f1_macro": resultados_cv,
        "modelo_vencedor": melhor_nome,
        "metricas_teste": metricas,
        "ambiente": info_ambiente(),
    }, ARQUIVO_METADADOS)
    registrar(f"Metadados/proveniência do modelo em {ARQUIVO_METADADOS}")

    with open(ARQUIVO_RELATORIO, "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print(f"Relatório salvo em {ARQUIVO_RELATORIO}")


if __name__ == "__main__":
    configurar_stdout()
    parser = argparse.ArgumentParser(description="Treina o classificador ementa -> tema (v4).")
    parser.add_argument("--min-por-classe", type=int, default=MIN_POR_CLASSE,
                        help=f"Descarta temas com menos exemplos que isso (padrão {MIN_POR_CLASSE}).")
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()
    treinar(args.min_por_classe, args.cv_folds)
