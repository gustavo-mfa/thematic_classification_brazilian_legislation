"""
Calibra o limiar de escalonamento do sistema de triagem SEM tocar no teste.

Protocolo:
 - Reconstrói o split de treino (mesma semente/filtro dos treinos).
 - Gera margens HONESTAS do estágio 1 via cross_val_predict (5 folds): cada
   exemplo do treino recebe o decision_function de um modelo que não o viu.
   Usar o modelo final sobre o próprio treino inflaria as margens.
 - Varre uma grade de limiares e mede, para cada um: fração escalada e
   acurácia do bucket ACEITO (margem >= limiar).
 - Escolhe o menor limiar cuja acurácia dos aceitos atinge --alvo (padrão
   0.95): escala-se o mínimo necessário para que aquilo que o SVM responde
   sozinho seja confiável no nível alvo. O árbitro cuida do resto.

Saídas (neste diretório):
 - limiar_triagem.json      -- limiar escolhido + estatísticas da calibração
 - relatorio_calibracao.txt -- grade completa e curva margem x acurácia

Uso:  python calibrar_limiar.py [--alvo 0.95] [--cv-folds 5]
"""
import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression  # noqa: F401 (paridade de imports com train_classifier)
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer

from nucleo_triagem import (
    ARQUIVO_LIMIAR, SEMENTE, carregar_splits, configurar_stdout,
)

# Réplica exata do pipeline vencedor de train_classifier.py (manter em sincronia).
def fazer_pipeline_svm():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            strip_accents="unicode", lowercase=True, ngram_range=(1, 2),
            min_df=2, sublinear_tf=True,
        )),
        ("clf", LinearSVC(class_weight="balanced", random_state=SEMENTE)),
    ])


def calibrar(alvo, cv_folds):
    log = []

    def registrar(msg=""):
        print(msg)
        log.append(str(msg))

    X_train, _, y_train, _ = carregar_splits()
    registrar(f"Treino: {len(X_train)} exemplos. Gerando margens por validação "
              f"cruzada ({cv_folds} folds)...")

    scores = cross_val_predict(
        fazer_pipeline_svm(), X_train, y_train,
        cv=cv_folds, method="decision_function", n_jobs=-1,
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

    with open(ARQUIVO_LIMIAR, "w", encoding="utf-8") as f:
        json.dump({"limiar": limiar_escolhido, "alvo": alvo, **stats_escolhido}, f, indent=2)
    registrar(f"\nLimiar salvo em {ARQUIVO_LIMIAR}")

    import os
    relatorio = os.path.join(os.path.dirname(ARQUIVO_LIMIAR), "relatorio_calibracao.txt")
    with open(relatorio, "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print(f"Relatório salvo em {relatorio}")


if __name__ == "__main__":
    configurar_stdout()
    parser = argparse.ArgumentParser(description="Calibra o limiar de escalonamento (treino/CV apenas).")
    parser.add_argument("--alvo", type=float, default=0.95,
                        help="Acurácia mínima desejada para os casos aceitos pelo SVM (padrão 0.95).")
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()
    calibrar(args.alvo, args.cv_folds)
