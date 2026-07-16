"""
Avaliação com SPLIT TEMPORAL do classificador ementa -> tema (v4).

Motivação: o split aleatório estratificado (train_classifier.py) mistura anos
no treino e no teste -- o modelo "vê o futuro" (vocabulário de 2026 ao
classificar textos de 2005), o que pode inflar as métricas em relação ao uso
real declarado do sistema: triar proposições RECÉM-APRESENTADAS. Este script
mede esse efeito treinando a MESMA arquitetura vencedora do protocolo
aleatório (TF-IDF + LinearSVC, hiperparâmetros idênticos via
train_classifier.fazer_pipeline) com corte temporal:

    treino: ano <= ANO_CORTE_TEMPORAL (2021)   ~79 mil exemplos
    teste : ano >  ANO_CORTE_TEMPORAL          ~15 mil exemplos (2022-2026)

O filtro de classes raras é o mesmo do split aleatório (aplicado sobre o
dataset completo), então o conjunto de 28 rótulos é idêntico nos dois
protocolos; linhas sem ano são excluídas (não têm a variável do split).

Além das métricas globais e por classe, o relatório traz:
 - acurácia/F1 por ANO de teste (o desempenho degrada com o horizonte?);
 - as maiores mudanças de prevalência de tema entre treino e teste
   (deslocamento da pauta legislativa, que afeta métricas ponderadas).

A arquitetura NÃO é re-selecionada aqui (nenhuma nova CV): usar o vencedor do
protocolo aleatório evita gastar o teste temporal em seleção de modelo.

Saídas (em outputs/):
 - relatorio_split_temporal.txt
 - metadados_split_temporal.json
 - modelo_tema_temporal.joblib  (estágio 1 da triagem temporal)

Uso:  python avaliar_split_temporal.py [--ano-corte 2021] [--min-por-classe 20]
"""
import argparse
import datetime
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, f1_score)

from comum import (
    ANO_CORTE_TEMPORAL, ARQUIVO_DATASET, DIR_OUTPUTS, MIN_POR_CLASSE,
    carregar_dataset, configurar_stdout, info_ambiente, salvar_json,
    sha256_arquivo,
)
from train_classifier import fazer_pipeline

ARQUIVO_RELATORIO = os.path.join(DIR_OUTPUTS, "relatorio_split_temporal.txt")
ARQUIVO_METADADOS = os.path.join(DIR_OUTPUTS, "metadados_split_temporal.json")
ARQUIVO_MODELO_TEMPORAL = os.path.join(DIR_OUTPUTS, "modelo_tema_temporal.joblib")


def avaliar(ano_corte, min_por_classe):
    log = []

    def registrar(msg=""):
        print(msg)
        log.append(str(msg))

    os.makedirs(DIR_OUTPUTS, exist_ok=True)

    df = carregar_dataset(min_por_classe)
    sem_ano = int(df["ano"].isna().sum())
    df = df[df["ano"].notna()]
    treino = df[df["ano"] <= ano_corte]
    teste = df[df["ano"] > ano_corte]

    registrar(f"Dataset: {ARQUIVO_DATASET} (SHA-256 {sha256_arquivo(ARQUIVO_DATASET)[:12]}...)")
    registrar(f"Split temporal: treino ano <= {ano_corte} ({len(treino)} ex.) | "
              f"teste ano > {ano_corte} ({len(teste)} ex.) | "
              f"{sem_ano} linhas sem ano excluídas")
    registrar(f"Classes: {df['tema'].nunique()} (mesmo filtro min_por_classe={min_por_classe} "
              "do split aleatório)")

    # Mesma arquitetura vencedora do protocolo aleatório; sem nova seleção.
    pipeline = fazer_pipeline("LinearSVC")
    pipeline.fit(treino["texto"], treino["tema"])
    y_pred = pipeline.predict(teste["texto"])
    y_test = teste["tema"].to_numpy()

    # Persiste o SVM temporal: é o estágio 1 da triagem temporal
    # (triagem/*.py --temporal), que não pode usar o modelo do split
    # aleatório sob pena de vazamento futuro->passado.
    joblib.dump(pipeline, ARQUIVO_MODELO_TEMPORAL)

    metricas = {
        "acuracia": float(accuracy_score(y_test, y_pred)),
        "acuracia_balanceada": float(balanced_accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "f1_ponderado": float(f1_score(y_test, y_pred, average="weighted")),
    }
    registrar()
    registrar("=== Avaliação no teste temporal (anos futuros ao treino) ===")
    registrar(f"Acurácia:             {metricas['acuracia']:.4f}")
    registrar(f"Acurácia balanceada:  {metricas['acuracia_balanceada']:.4f}")
    registrar(f"F1-macro:             {metricas['f1_macro']:.4f}")
    registrar(f"F1-ponderado:         {metricas['f1_ponderado']:.4f}")
    registrar()
    registrar(classification_report(y_test, y_pred, digits=3, zero_division=0))

    # Desempenho por ano de teste: o horizonte importa?
    registrar("=== Desempenho por ano de teste ===")
    registrar(f"{'ano':>5} | {'n':>6} | {'acurácia':>9} | {'F1-macro':>9}")
    por_ano = {}
    for ano in sorted(teste["ano"].unique()):
        mask = (teste["ano"] == ano).to_numpy()
        acc = accuracy_score(y_test[mask], y_pred[mask])
        f1m = f1_score(y_test[mask], y_pred[mask], average="macro")
        por_ano[int(ano)] = {"n": int(mask.sum()), "acuracia": float(acc),
                             "f1_macro": float(f1m)}
        registrar(f"{int(ano):>5} | {mask.sum():>6} | {acc:9.4f} | {f1m:9.4f}")

    # Deslocamento de prevalência treino -> teste (mudança de pauta)
    prev_treino = treino["tema"].value_counts(normalize=True)
    prev_teste = teste["tema"].value_counts(normalize=True)
    shift = (prev_teste - prev_treino).reindex(prev_treino.index).fillna(-prev_treino)
    registrar()
    registrar("=== Maiores mudanças de prevalência (p.p., treino -> teste) ===")
    ordenado = shift.abs().sort_values(ascending=False).head(8).index
    for tema in ordenado:
        registrar(f"  {shift[tema] * 100:+6.2f}  {tema}  "
                  f"({prev_treino.get(tema, 0) * 100:.2f}% -> {prev_teste.get(tema, 0) * 100:.2f}%)")

    salvar_json({
        "gerado_em": datetime.datetime.now().isoformat(timespec="seconds"),
        "script": "pipeline/avaliar_split_temporal.py",
        "dataset_sha256": sha256_arquivo(ARQUIVO_DATASET),
        "parametros": {
            "ano_corte": ano_corte,
            "min_por_classe": min_por_classe,
            "modelo": "LinearSVC (arquitetura vencedora do split aleatório, sem nova seleção)",
        },
        "tamanhos": {"treino": int(len(treino)), "teste": int(len(teste)),
                     "linhas_sem_ano_excluidas": sem_ano},
        "metricas_teste_temporal": metricas,
        "metricas_por_ano": por_ano,
        "ambiente": info_ambiente(),
    }, ARQUIVO_METADADOS)

    with open(ARQUIVO_RELATORIO, "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print(f"\nRelatório salvo em {ARQUIVO_RELATORIO}")
    print(f"Metadados salvos em {ARQUIVO_METADADOS}")


if __name__ == "__main__":
    configurar_stdout()
    parser = argparse.ArgumentParser(
        description="Avalia o SVM com split temporal (treina no passado, testa no futuro).")
    parser.add_argument("--ano-corte", type=int, default=ANO_CORTE_TEMPORAL)
    parser.add_argument("--min-por-classe", type=int, default=MIN_POR_CLASSE)
    args = parser.parse_args()
    avaliar(args.ano_corte, args.min_por_classe)
