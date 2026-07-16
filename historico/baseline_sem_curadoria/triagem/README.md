# Triagem em dois estágios (SVM + árbitro BERT)

Implementação da recomendação do relatório de avaliação: os dois modelos
individuais empatam no agregado (SVM 0.868 / BERT 0.871 de acurácia), mas erram
em lugares diferentes — o SVM é praticamente perfeito quando está confiante, e o
BERT agrega valor justamente nos casos ambíguos. A triagem explora isso:

```
ementa -> SVM (microssegundos) -> margem >= limiar? -> resposta final
                                     |
                                     v  (margem baixa: caso ambíguo)
                              BERT arbitra entre os top-3 do SVM -> resposta final
```

- **Margem** = diferença entre o score da 1ª e da 2ª classe no
  `decision_function` do SVM — quanto menor, mais ambíguo o caso.
- O árbitro **só escolhe entre os candidatos do SVM** (top-3), concentrando a
  capacidade semântica do transformer na dúvida real em vez de reabrir as 30
  classes.
- Resultado prático: latência/custo de SVM na grande maioria dos casos, com o
  BERT pago só na fração ambígua.

## Scripts (rodar de qualquer diretório; caminhos resolvidos pelo próprio arquivo)

| script | papel |
|---|---|
| `nucleo_triagem.py` | biblioteca compartilhada (split, estágio 1, árbitro, sistema completo) — não executável |
| `calibrar_limiar.py` | escolhe o limiar **usando só o treino** (margens honestas via `cross_val_predict`); salva `limiar_triagem.json` |
| `avaliar_triagem.py` | avaliação única no mesmo teste 80/20 dos relatórios individuais + análise de sensibilidade; salva `relatorio_triagem.txt` |
| `prever_triagem.py` | uso final: classifica ementas mostrando margem, escalonamento e decisão |

Ordem: `calibrar_limiar.py` → `avaliar_triagem.py` → `prever_triagem.py`.

## Protocolo de validação

O limiar é um hiperparâmetro e por isso é escolhido **sem tocar no teste**:
`calibrar_limiar.py` gera margens de validação cruzada dentro do treino e pega o
menor limiar em que os casos aceitos pelo SVM atingem a acurácia alvo
(`--alvo`, padrão 0.95). O teste é usado uma única vez, em
`avaliar_triagem.py`, no limiar calibrado. A varredura de limiares no fim do
relatório é análise de sensibilidade, não seleção.

## Dependências

Estágio 1: as mesmas do projeto (pandas, scikit-learn, joblib) + os artefatos
`../modelo_tema.joblib` e `../dataset_temas_camara.csv`.
Árbitro: `torch` (CPU serve) e `transformers`, com a pasta `../modelo_transformer/`
treinada no Colab (ver `../README_transformer.md`).

## Extensões previstas (não implementadas)

- Árbitro LLM: a interface do árbitro (textos + candidatos → rótulo) é
  deliberadamente simples para permitir trocar o BERT por um agente LLM que
  receba as definições das classes candidatas e justifique a escolha.
- Ensemble explícito por tema (one-vs-rest calibrado) e rotulagem assistida por
  LLM dos casos multi-tema — ver relatório geral de avaliação.
