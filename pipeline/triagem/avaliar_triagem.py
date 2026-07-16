"""
Avalia o sistema de triagem completo no MESMO teste 80/20 dos relatórios
individuais (comum.carregar_splits), permitindo comparação direta entre
SVM sozinho, BERT sozinho e a triagem (SVM + árbitro).

O limiar vem de limiar_triagem.json (calibrado só com treino/CV); o teste é
usado uma única vez, aqui. A varredura de limiares alternativos impressa no
final é ANÁLISE DE SENSIBILIDADE, não seleção -- o número oficial é o do
limiar calibrado.

Com --temporal, avalia a variante temporal ponta a ponta: SVM treinado só no
passado (modelo_tema_temporal.joblib), árbitro BERT temporal
(modelo_transformer_temporal/), limiar de limiar_triagem_temporal.json e
teste 2022-2026 -- nenhum artefato do protocolo aleatório é tocado.

Uso:  python avaliar_triagem.py [--limiar X] [--batch 32] [--temporal]
Saída: ../outputs/triagem/relatorio_triagem[_temporal].txt
"""
import argparse
import os

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

import json

from nucleo_triagem import (
    Arbitro, DIR_SAIDA_TRIAGEM, Estagio1, carregar_splits_do_protocolo,
    configurar_stdout, info_ambiente, ler_limiar,
)

SWEEP = [0.25, 0.5, 0.75, 1.0, 1.25]


def avaliar(limiar, batch, temporal=False):
    log = []

    def registrar(msg=""):
        print(msg)
        log.append(str(msg))

    os.makedirs(DIR_SAIDA_TRIAGEM, exist_ok=True)

    _, X_test, _, y_test = carregar_splits_do_protocolo(temporal)
    y_test = np.asarray(y_test)
    textos = list(X_test)
    protocolo = "temporal (teste 2022-2026)" if temporal else "aleatório estratificado"
    registrar(f"Teste ({protocolo}): {len(textos)} exemplos | limiar calibrado: {limiar}")
    registrar(f"Ambiente: {json.dumps(info_ambiente())}")

    registrar("\nEstágio 1 (SVM) em todo o teste...")
    estagio1 = Estagio1(temporal)
    analise = estagio1.analisar(textos)
    pred_svm = analise["predicao_svm"].to_numpy()
    margens = analise["margem"].to_numpy()

    acc_svm = accuracy_score(y_test, pred_svm)
    f1_svm = f1_score(y_test, pred_svm, average="macro")
    registrar(f"SVM sozinho: acurácia {acc_svm:.4f} | F1-macro {f1_svm:.4f}")

    # Arbitra de uma vez todos os casos abaixo do maior limiar analisado;
    # cada linha da varredura reutiliza o subconjunto que lhe cabe.
    limiar_max = max(SWEEP + [limiar])
    idx_arb = np.where(margens < limiar_max)[0]
    registrar(f"\nÁrbitro (BERT, CPU) em {len(idx_arb)} casos com margem < {limiar_max} "
              f"({len(idx_arb) / len(textos):.1%} do teste)...")
    arbitro = Arbitro(temporal)
    rotulos_arb, _ = arbitro.decidir(
        [textos[i] for i in idx_arb],
        [analise.at[i, "candidatos"] for i in idx_arb],
        batch=batch, progresso=True,
    )
    pred_arb_total = pred_svm.copy()
    pred_arb_total[idx_arb] = rotulos_arb

    def montar_final(t):
        final = pred_svm.copy()
        troca = margens < t
        final[troca] = pred_arb_total[troca]
        return final, troca

    # --- Resultado oficial no limiar calibrado ---
    final, escalados = montar_final(limiar)
    acc_tri = accuracy_score(y_test, final)
    f1_tri = f1_score(y_test, final, average="macro")

    registrar("\n=== Resultado oficial (limiar calibrado) ===")
    registrar(f"Escalonados: {escalados.mean():.1%} dos casos")
    registrar(f"Triagem: acurácia {acc_tri:.4f} | F1-macro {f1_tri:.4f}")
    dir_bert = "modelo_transformer_temporal" if temporal else "modelo_transformer"
    registrar(f"  (SVM sozinho neste mesmo teste: {acc_svm:.4f} / {f1_svm:.4f}; "
              f"BERT sozinho: ver outputs/{dir_bert}/training_report.txt)")
    if escalados.any():
        acc_svm_esc = accuracy_score(y_test[escalados], pred_svm[escalados])
        acc_arb_esc = accuracy_score(y_test[escalados], pred_arb_total[escalados])
        registrar(f"Só nos escalonados: SVM {acc_svm_esc:.4f} -> árbitro {acc_arb_esc:.4f}")
    registrar()
    registrar(classification_report(y_test, final, digits=3, zero_division=0))

    # --- Sensibilidade ao limiar (análise, não seleção) ---
    registrar("=== Sensibilidade ao limiar ===")
    registrar(f"{'limiar':>7} | {'escalados':>9} | {'acurácia':>9} | {'F1-macro':>9}")
    for t in sorted(set(SWEEP + [limiar])):
        f, esc = montar_final(t)
        marcador = " <- calibrado" if t == limiar else ""
        registrar(f"{t:7.2f} | {esc.mean():9.1%} | {accuracy_score(y_test, f):9.4f} | "
                  f"{f1_score(y_test, f, average='macro'):9.4f}{marcador}")

    sufixo = "_temporal" if temporal else ""
    arquivo_relatorio = os.path.join(DIR_SAIDA_TRIAGEM, f"relatorio_triagem{sufixo}.txt")
    with open(arquivo_relatorio, "w", encoding="utf-8") as fh:
        fh.write("\n".join(log))
    print(f"\nRelatório salvo em {arquivo_relatorio}")


if __name__ == "__main__":
    configurar_stdout()
    parser = argparse.ArgumentParser(description="Avalia a triagem no split de teste.")
    parser.add_argument("--limiar", type=float, default=None,
                        help="Sobrescreve o limiar calibrado (padrão: limiar_triagem[_temporal].json).")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--temporal", action="store_true",
                        help="Avalia a triagem do protocolo temporal (SVM e BERT temporais).")
    args = parser.parse_args()
    avaliar(args.limiar if args.limiar is not None else ler_limiar(args.temporal),
            args.batch, args.temporal)
