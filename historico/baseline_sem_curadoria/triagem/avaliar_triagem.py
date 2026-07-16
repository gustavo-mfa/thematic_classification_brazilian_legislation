"""
Avalia o sistema de triagem completo no MESMO teste 80/20 dos dois relatórios
individuais (mesma semente/filtro), permitindo comparação direta:

  SVM sozinho            -> acurácia 0.868 / F1-macro 0.787 (training_report.txt)
  BERTimbau sozinho      -> acurácia 0.867 / F1-macro 0.795 (modelo_transformer/)
  Triagem (SVM+árbitro)  -> medida aqui, junto com a taxa de escalonamento.

O limiar vem de limiar_triagem.json (calibrado só com treino/CV); o teste é
usado uma única vez, aqui. A varredura de limiares alternativos impressa no
final é ANÁLISE DE SENSIBILIDADE, não seleção -- o número oficial é o do
limiar calibrado.

Uso:  python avaliar_triagem.py [--limiar X] [--batch 32]
Saída: relatorio_triagem.txt (neste diretório)
"""
import argparse
import os

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

from nucleo_triagem import (
    Arbitro, Estagio1, carregar_splits, configurar_stdout, ler_limiar,
)

DIR_TRIAGEM = os.path.dirname(os.path.abspath(__file__))
ARQUIVO_RELATORIO = os.path.join(DIR_TRIAGEM, "relatorio_triagem.txt")

SWEEP = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]


def avaliar(limiar, batch):
    log = []

    def registrar(msg=""):
        print(msg)
        log.append(str(msg))

    _, X_test, _, y_test = carregar_splits()
    y_test = np.asarray(y_test)
    textos = list(X_test)
    registrar(f"Teste: {len(textos)} exemplos | limiar calibrado: {limiar}")

    registrar("\nEstágio 1 (SVM) em todo o teste...")
    estagio1 = Estagio1()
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
    arbitro = Arbitro()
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
    registrar(f"  (SVM sozinho: {acc_svm:.4f} / {f1_svm:.4f}; "
              f"BERT sozinho, do relatório: 0.8670 / 0.7950)")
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

    with open(ARQUIVO_RELATORIO, "w", encoding="utf-8") as fh:
        fh.write("\n".join(log))
    print(f"\nRelatório salvo em {ARQUIVO_RELATORIO}")


if __name__ == "__main__":
    configurar_stdout()
    parser = argparse.ArgumentParser(description="Avalia a triagem no split de teste.")
    parser.add_argument("--limiar", type=float, default=None,
                        help="Sobrescreve o limiar calibrado (padrão: limiar_triagem.json).")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    avaliar(args.limiar if args.limiar is not None else ler_limiar(), args.batch)
