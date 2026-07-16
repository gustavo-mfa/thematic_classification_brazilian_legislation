"""
Prediz o tema de uma ementa usando o modelo treinado por train_classifier.py.

Uso:
    python predict_tema.py "Dispõe sobre a criação de programa de saúde bucal nas escolas."
    python predict_tema.py            # modo interativo (uma ementa por linha)

Mostra o tema previsto e, quando o modelo expõe score por classe
(decision_function ou predict_proba), o top-3 de temas mais prováveis.
"""
import os
import sys

import joblib
import numpy as np

ARQUIVO_MODELO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelo_tema.joblib")


def top_k(pipeline, ementa, k=3):
    classes = pipeline.classes_
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        scores = pipeline.predict_proba([ementa])[0]
    else:
        scores = pipeline.decision_function([ementa])[0]
        if scores.ndim == 0:  # caso binário degenerado
            scores = np.array([-scores, scores])
    ordem = np.argsort(scores)[::-1][:k]
    return [(classes[i], float(scores[i])) for i in ordem]


def prever(pipeline, ementa):
    print(f'\nEmenta: "{ementa}"')
    ranking = top_k(pipeline, ementa)
    print(f"Tema previsto: {ranking[0][0]}")
    print("Top 3:")
    for tema, score in ranking:
        print(f"  {score:8.3f}  {tema}")


def main():
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not os.path.exists(ARQUIVO_MODELO):
        sys.exit(f"Modelo não encontrado em {ARQUIVO_MODELO}. Rode train_classifier.py antes.")
    pipeline = joblib.load(ARQUIVO_MODELO)

    if len(sys.argv) > 1:
        prever(pipeline, " ".join(sys.argv[1:]))
    else:
        print("Modo interativo: digite uma ementa por linha (linha vazia encerra).")
        for linha in sys.stdin:
            linha = linha.strip()
            if not linha:
                break
            prever(pipeline, linha)


if __name__ == "__main__":
    main()
