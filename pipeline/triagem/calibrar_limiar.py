"""
Calibra o limiar de escalonamento do sistema de triagem SEM tocar no teste.

Protocolo:
 - Reconstrói o split de treino (comum.carregar_splits -- mesma semente e
   filtro dos treinos).
 - Gera margens HONESTAS do estágio 1 via cross_val_predict (5 folds): cada
   exemplo do treino recebe o decision_function de um modelo que não o viu.
 - Varre uma grade de limiares e mede, para cada um: fração escalada e
   acurácia do bucket ACEITO (margem >= limiar).
 - Escolhe o menor limiar cuja acurácia dos aceitos atinge --alvo (padrão
   0.95). O árbitro cuida do resto.

Correção sobre a v2: o pipeline do SVM vem de train_classifier.fazer_pipeline
(sem réplica manual de hiperparâmetros que podia dessincronizar).

Saídas (em ../outputs/triagem/):
 - limiar_triagem.json      -- limiar escolhido + estatísticas da calibração
 - relatorio_calibracao.txt -- grade completa e curva margem x acurácia

Com --temporal, calibra a variante temporal: margens vindas do treino
2001-2021 (comum.carregar_splits_temporais) e limiar salvo em
limiar_triagem_temporal.json -- o teste 2022-2026 segue intocado.

Uso:  python calibrar_limiar.py [--alvo 0.95] [--cv-folds 5] [--temporal]
"""
import argparse
import json
import os

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from nucleo_triagem import (
    DIR_SAIDA_TRIAGEM, DIR_V4, SEMENTE,
    arquivo_limiar, carregar_splits_do_protocolo, configurar_stdout,
    info_ambiente,
)

import sys
sys.path.insert(0, DIR_V4)
from train_classifier import fazer_pipeline  # noqa: E402


def calibrar(alvo, cv_folds, temporal=False):
    log = []

    def registrar(msg=""):
        print(msg)
        log.append(str(msg))

    os.makedirs(DIR_SAIDA_TRIAGEM, exist_ok=True)

    X_train, _, y_train, _ = carregar_splits_do_protocolo(temporal)
    protocolo = "temporal (treino <= 2021)" if temporal else "aleatório estratificado"
    registrar(f"Treino ({protocolo}): {len(X_train)} exemplos. Gerando margens "
              f"por validação cruzada ({cv_folds} folds)...")

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=SEMENTE)
    scores = cross_val_predict(
        fazer_pipeline("LinearSVC"), X_train, y_train,
        cv=cv, method="decision_function", n_jobs=-1,
    )
    classes = np.unique(y_train)
    ordem = np.argsort(-scores, axis=1)
    n = np.arange(len(X_train))
    margens = scores[n, ordem[:, 0]] - scores[n, ordem[:, 1]]
    acertos = classes[ordem[:, 0]] == np.asarray(y_train)

    registrar(f"Acurácia global (CV): {acertos.mean():.4f}")
    registrar()
    registrar("=== Curva margem x acurácia (grade de limiares) ===")
    registrar(f"{'limiar':>7} | {'escalados':>9} | {'acur. aceitos':>13} | {'acur. escalados':>15}")

    grade = np.round(np.arange(0.0, 1.51, 0.05), 2)
    limiar_escolhido = None
    stats_escolhido = None
    for t in grade:
        aceitos = margens >= t
        frac_esc = 1 - aceitos.mean()
        acc_aceitos = acertos[aceitos].mean() if aceitos.any() else float("nan")
        acc_escalados = acertos[~aceitos].mean() if (~aceitos).any() else float("nan")
        registrar(f"{t:7.2f} | {frac_esc:9.1%} | {acc_aceitos:13.4f} | {acc_escalados:15.4f}")
        if limiar_escolhido is None and acc_aceitos >= alvo:
            limiar_escolhido = float(t)
            stats_escolhido = {
                "frac_escalada_treino": float(frac_esc),
                "acuracia_aceitos_treino": float(acc_aceitos),
                "acuracia_escalados_treino": float(acc_escalados),
            }

    if limiar_escolhido is None:
        limiar_escolhido = float(grade[-1])
        registrar(f"\nAVISO: alvo {alvo} não atingido na grade; usando o limiar máximo.")
        aceitos = margens >= limiar_escolhido
        stats_escolhido = {
            "frac_escalada_treino": float(1 - aceitos.mean()),
            "acuracia_aceitos_treino": float(acertos[aceitos].mean()),
            "acuracia_escalados_treino": float(acertos[~aceitos].mean()),
        }

    registrar()
    registrar(f"Limiar escolhido (menor com acurácia dos aceitos >= {alvo}): "
              f"{limiar_escolhido}")
    registrar(f"  -> escala {stats_escolhido['frac_escalada_treino']:.1%} dos casos; "
              f"aceitos ficam em {stats_escolhido['acuracia_aceitos_treino']:.4f}; "
              f"escalados sozinhos estariam em "
              f"{stats_escolhido['acuracia_escalados_treino']:.4f} (é onde o árbitro atua).")

    caminho_limiar = arquivo_limiar(temporal)
    with open(caminho_limiar, "w", encoding="utf-8") as f:
        json.dump({"limiar": limiar_escolhido, "alvo": alvo, "cv_folds": cv_folds,
                   "semente": SEMENTE, "temporal": temporal, **stats_escolhido,
                   "ambiente": info_ambiente()},
                  f, indent=2)
    registrar(f"\nLimiar salvo em {caminho_limiar}")

    sufixo = "_temporal" if temporal else ""
    relatorio = os.path.join(DIR_SAIDA_TRIAGEM, f"relatorio_calibracao{sufixo}.txt")
    with open(relatorio, "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print(f"Relatório salvo em {relatorio}")


if __name__ == "__main__":
    configurar_stdout()
    parser = argparse.ArgumentParser(description="Calibra o limiar de escalonamento (treino/CV apenas).")
    parser.add_argument("--alvo", type=float, default=0.95,
                        help="Acurácia mínima desejada para os casos aceitos pelo SVM (padrão 0.95).")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--temporal", action="store_true",
                        help="Calibra a triagem do protocolo temporal (treino 2001-2021).")
    args = parser.parse_args()
    calibrar(args.alvo, args.cv_folds, args.temporal)
