# Classificação temática de proposições legislativas brasileiras

Pipeline reprodutível que constrói um corpus curado de **94.766 ementas** de
proposições da Câmara dos Deputados (2001–2026) rotuladas com **28 temas** da
taxonomia oficial, e treina/compara três classificadores ementa→tema:
TF-IDF + SVM linear, BERTimbau ajustado e uma **triagem em dois estágios**
(SVM decide os casos de margem alta; BERT arbitra os demais entre os top-3 do
SVM). Avaliação em dois protocolos: split aleatório estratificado e split
temporal (treina até 2021, testa 2022–2026).

Artigo completo: [`gustavo-aquino-data-science.pdf`](gustavo-aquino-data-science.pdf).

| Modelo | Aleatório: acc / F1-macro | Temporal: acc / F1-macro | Uso do BERT |
|---|---|---|---|
| TF-IDF + SVM linear | 0,855 / 0,825 | 0,890 / 0,821 | 0% |
| BERTimbau (fine-tuned) | 0,858 / 0,832 | 0,902 / 0,839 | 100% |
| Triagem (SVM → BERT) | **0,865 / 0,840** | **0,903 / 0,840** | 26,8% / 28,8% |

## Estrutura

```
pipeline/      código principal (dados -> modelos -> avaliações) + notebook Colab
analise/       geração das figuras/tabelas do artigo a partir dos artefatos
ferramentas/   download dos modelos da Release + empacotamento de assets
historico/     abordagens anteriores, superadas (documentadas no artigo)
dados_camara/  cache bruto (não versionado; ver "Dados" abaixo)
artigo.pdf     o artigo (formato SBC)
```

## Uso rápido (só inferência, CPU)

```bash
pip install -r pipeline/requirements.txt -r pipeline/requirements-opcionais.txt
python ferramentas/baixar_modelos.py     # baixa SVMs + BERTs da Release (confere SHA-256)
python pipeline/predict_tema.py "Dispõe sobre a criação de programa de saúde bucal nas escolas."
python pipeline/triagem/prever_triagem.py "..."   # triagem completa (SVM + árbitro)
```

## Reprodução completa

```bash
pip install -r pipeline/requirements.txt
cd pipeline
python build_dataset.py            # ingestão + curadoria (baixa o cache que faltar)
python train_classifier.py         # CV de 3 baselines + avaliação única no teste
python avaliar_split_temporal.py   # mesma arquitetura, treino <=2021 / teste >2021

# BERTimbau (GPU): abra pipeline/colab_finetune.ipynb no Google Colab, rode as
# células (treina as variantes aleatória e temporal) e extraia os zips
# resultantes em pipeline/outputs/.

pip install -r requirements-opcionais.txt   # torch/transformers p/ triagem (CPU)
cd triagem
python calibrar_limiar.py   && python avaliar_triagem.py              # protocolo aleatório
python calibrar_limiar.py --temporal && python avaliar_triagem.py --temporal

cd ../../analise
python gerar_figuras.py            # figuras/tabelas do artigo (requer matplotlib)
```

Detalhes de cada etapa, decisões de curadoria e números de referência:
[`pipeline/README.md`](pipeline/README.md).

## Dados e reprodutibilidade

- O **dataset curado** (`pipeline/data/dataset_temas_v4.csv`) está versionado,
  junto com sua proveniência completa (`provenance.json`: URL, SHA-256, data e
  contagens de cada etapa de curadoria sobre cada arquivo de entrada).
- O **cache bruto** (`dados_camara/`, ~740 MB) não é versionado.
  `build_dataset.py` baixa tudo de novo do portal — mas o portal **reprocessa
  os arquivos continuamente**, então um novo download pode não bater com os
  hashes registrados. Para reprodução byte-a-byte, baixe o snapshot exato:
  `python ferramentas/baixar_modelos.py --com-dados`.
- Os **modelos treinados** (2× SVM ~32 MB, 2× BERTimbau ~417 MB) são assets da
  Release; `baixar_modelos.py` confere o SHA-256 de cada um antes de extrair.
- Toda aleatoriedade usa semente 42; os splits, o filtro de classes e a
  montagem do texto vivem numa única implementação (`pipeline/comum.py`)
  compartilhada por todos os modelos.

## Uso de Inteligência Artificial

Durante o desenvolvimento da pesquisa e do código deste repositório, ferramentas de Inteligência Artificial Generativa (modelos Claude e Gemini) foram utilizadas como apoio nas seguintes tarefas:

* **Revisão e Documentação:** Auxílio na refatoração, padronização e documentação dos scripts, visando maior clareza e boas práticas de código.
* **Avaliação de Conteúdo:** Apoio na análise em lote de centenas de textos curtos, acelerando a extração de características e a avaliação inicial dos conteúdos abordados.

Todas as saídas geradas por IA foram rigorosamente revisadas e validadas pelos autores para garantir a precisão e a integridade metodológica do trabalho.

## Licença

Código sob licença MIT ([LICENSE](LICENSE)). Os dados derivam dos
[Dados Abertos da Câmara dos Deputados](https://dadosabertos.camara.leg.br).
