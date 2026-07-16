"""
Classifica ementas com o sistema de triagem em dois estágios (v4).

Uso:
    python prever_triagem.py "Ementa a classificar..."
    python prever_triagem.py            # modo interativo (uma ementa por linha)

Para cada ementa mostra a decisão do SVM com sua margem; se a margem ficar
abaixo do limiar calibrado, mostra também a arbitragem do BERTimbau entre os
top-3 candidatos e qual resposta valeu como final.
"""
import sys

from nucleo_triagem import ClassificadorTriagem, configurar_stdout


def prever(sistema, ementa):
    resultado = sistema.prever([ementa]).iloc[0]
    print(f'\nEmenta: "{ementa}"')
    print(f"Estágio 1 (SVM): {resultado['predicao_svm']} "
          f"(margem {resultado['margem']:.3f}, limiar {sistema.limiar})")
    if resultado["estagio"] == "svm":
        print("Margem suficiente -> decisão aceita sem arbitragem.")
    else:
        print(f"Margem baixa -> arbitragem entre: {', '.join(resultado['candidatos'])}")
        print(f"Árbitro (BERT): {resultado['predicao_final']} "
              f"({resultado['prob_arbitro']:.1%} entre os candidatos)")
    print(f"Tema final: {resultado['predicao_final']}")


def main():
    configurar_stdout()
    sistema = ClassificadorTriagem()
    if len(sys.argv) > 1:
        prever(sistema, " ".join(sys.argv[1:]))
    else:
        print("Modo interativo: digite uma ementa por linha (linha vazia encerra).")
        for linha in sys.stdin:
            linha = linha.strip()
            if not linha:
                break
            prever(sistema, linha)


if __name__ == "__main__":
    main()
