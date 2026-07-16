# pipeline/ — ementa → tema (Câmara dos Deputados)

Revisão completa da baseline inicial (`../historico/baseline_sem_curadoria/`,
referida como "v2" nos relatórios antigos) com foco em três coisas que faltavam lá:
**qualidade de dados** (outliers, duplicatas, vazamento treino/teste),
**curadoria documentada dos temas** (desbalanceamento e sobreposição
semântica) e **reprodutibilidade com proveniência** (cada artefato registra
de onde veio, com que parâmetros e sobre quais bytes de entrada).

Todo código e toda saída vivem dentro desta pasta. A única entrada
externa é o cache bruto compartilhado `../dados_camara/` (CSVs anuais do
portal de dados abertos da Câmara), cuja proveniência (URL, SHA-256, data)
é registrada a cada execução.

## Estrutura

```
pipeline/
├── comum.py                  # constantes e funções compartilhadas (split único!)
├── build_dataset.py          # estágio 1: ingestão + curadoria -> data/
├── train_classifier.py       # estágio 2: TF-IDF + baselines -> outputs/
├── avaliar_split_temporal.py # avaliação com split temporal (treina <=2021, testa >2021)
├── predict_tema.py           # CLI de predição com o modelo salvo
├── finetune_transformer.py   # BERTimbau (rodar em GPU/Colab; inferência em CPU)
├── colab_finetune.ipynb      # wrapper p/ rodar o fine-tune no Google Colab
├── triagem/                  # sistema em 2 estágios (SVM + árbitro BERT)
│   ├── nucleo_triagem.py     #   biblioteca compartilhada (não executável)
│   ├── calibrar_limiar.py    #   1º: calibra o limiar (só treino/CV)
│   ├── avaliar_triagem.py    #   2º: avaliação única no teste
│   └── prever_triagem.py     #   CLI/interativo
├── requirements.txt          # núcleo (pandas/sklearn/...)
├── requirements-opcionais.txt# torch/transformers (BERT+triagem) e matplotlib
├── data/                     # SAÍDA do estágio 1
│   ├── dataset_temas_v4.csv
│   ├── provenance.json       # proveniência completa (ver abaixo)
│   └── relatorio_curadoria.txt
└── outputs/                  # SAÍDA do estágio 2 em diante
    ├── modelo_tema.joblib
    ├── training_report.txt
    ├── matriz_confusao.csv
    ├── metadados_modelo.json # proveniência do modelo (SHA-256 do dataset etc.)
    ├── relatorio_split_temporal.txt / metadados_split_temporal.json
    ├── modelo_tema_temporal.joblib      # SVM do split temporal (estágio 1 da triagem temporal)
    ├── modelo_transformer/              # (copiado do Colab; training_report.txt incluso)
    ├── modelo_transformer_temporal/     # idem, treinado com --split-temporal
    └── triagem/              # limiares calibrados + relatórios (aleatório e _temporal)
```

## Como rodar (ordem)

```bash
pip install -r requirements.txt

python build_dataset.py        # ~1 min com o cache presente; baixa o que faltar
python train_classifier.py    # CV de 3 candidatos + avaliação única no teste
python avaliar_split_temporal.py  # mesma arquitetura, treino <=2021 / teste >2021
python predict_tema.py "Dispõe sobre a criação de programa de saúde bucal nas escolas."

# Opcional (GPU/Colab): abra colab_finetune.ipynb no Colab (clona o repo, treina
# e baixa os zips), ou rode `python finetune_transformer.py --treinar` manualmente.
# (--split-temporal treina a variante temporal em modelo_transformer_temporal/.)
# O download do BERTimbau desliga o backend Xet do HF Hub (que trava no Colab
# com a barra presa em N% do pytorch_model.bin) e retenta com retomada; se a
# rede do Colab estiver ruim, definir HF_TOKEN também ajuda (limites maiores).

# Opcional (triagem; requer os dois modelos e torch/transformers em CPU):
cd triagem
python calibrar_limiar.py      # usa SÓ o treino (cross_val_predict)
python avaliar_triagem.py      # única avaliação no teste
python prever_triagem.py "Ementa..."

# Variante temporal da triagem (requer modelo_tema_temporal.joblib, salvo por
# avaliar_split_temporal.py, e modelo_transformer_temporal/ vindo do Colab):
python calibrar_limiar.py --temporal
python avaliar_triagem.py --temporal
```

## O que foi corrigido em relação à v2 (com números da execução de referência)

Execução de referência: anos 2001–2026, 116.933 linhas ingeridas → **94.766
linhas finais, 28 temas**. Cada etapa abaixo está registrada com contagens em
`data/provenance.json` (`etapas_curadoria`) e `data/relatorio_curadoria.txt`.

### 1. Outliers e lixo textual (não tratados na v2)

- **Ementas-placeholder** (−68): textos como `"p"` e `"a"` — um deles
  aparecia 60 vezes com 15 temas diferentes — passavam pelo filtro de
  "ementa não vazia" da v2 e entravam no treino como ruído puro. Regra nova:
  descarta ementa com menos de 20 caracteres, menos de 3 palavras ou sem
  conteúdo alfabético. O limite de 20 foi escolhido por inspeção: as menores
  ementas legítimas ("Institui o Dia do Yôga.", "Extingue a prisão
  especial.") têm 22–29 caracteres; o percentil 0,1% da distribuição é 29.
- **Ementas gigantes** (−105): acima de 2.000 caracteres (~percentil 99,9;
  máximo observado 7.922). São submissões em lote que listam dezenas de atos
  numa ementa só — um rótulo único não descreve o texto de forma confiável.

### 2. Deduplicação por texto e vazamento treino/teste (bug da v2)

A v2 deduplicava apenas por `id`; ~9,6 mil linhas tinham texto de ementa
idêntico (após normalização de acentos/caixa/espaços) sob ids diferentes.
Consequências: (a) o mesmo texto caía no treino E no teste, inflando as
métricas; (b) 575 textos apareciam com temas conflitantes — ruído de rótulo.

- **Textos com temas conflitantes** (−1.441): todas as ocorrências removidas
  (não há como decidir o rótulo certo).
- **Textos duplicados com o mesmo tema** (−3.976): mantida 1 ocorrência
  (determinística: menor `id`).

### 3. Boilerplate de outorga de radiodifusão (−16.250) — principal causa do desbalanceamento

Na v2, "Comunicações" tinha 19.373 exemplos (6,9× a mediana das classes),
dos quais **16,3 mil eram atos administrativos de outorga/renovação/perempção
de concessões de rádio e TV** (tipos TVR/PDC/PDL/MSC) com texto gerado por
template ("Aprova o ato que renova a concessão outorgada à Rádio X para
explorar serviço de radiodifusão..."). Isso distorcia o dataset de duas
formas: inflava o desbalanceamento e tornava a classe trivialmente separável
(precisão 0,988 na v2), maquiando a acurácia global.

A v4 remove esses atos por casamento de padrão (serviço de radiodifusão +
verbo de outorga, sobre texto normalizado); 99,95% das linhas casadas eram de
Comunicações. Projetos de lei que *discutem* radiodifusão (política setorial,
146 INC + 103 PL etc.) **são mantidos** — não têm o verbo de outorga.
Comunicações cai para 2.888 exemplos, a mesma ordem das demais classes.
`--manter-outorgas` desliga o filtro para estudos de sensibilidade.

> Consequência esperada e desejada: a acurácia global da v4 tende a ser
> ligeiramente MENOR que a da v2, porque removemos 16 mil exemplos triviais e
> milhares de duplicatas vazadas. O número novo é mais honesto, não pior.

### 4. Curadoria semântica de temas (revisão do filtro de temas)

Além do guarda-corpo `--min-por-classe` (20) herdado da v2, três temas são
**excluídos por decisão documentada** (justificativa completa também em
`provenance.json > temas_excluidos_justificativa`):

| Tema excluído | n | Justificativa |
|---|---|---|
| Ciências Sociais e Humanas | 3 | Sem massa mínima; conteúdo heterogêneo (migração, censo, portarias). |
| Direito Constitucional | 66 | As matérias constitucionais são rotuladas pelo tema da *matéria* (Direitos Humanos, Política/Eleições, Processo Legislativo...); resta um resíduo indistinguível. F1 0,37 na v2 com 13 exemplos de teste. |
| Direito e Justiça | 272 | Classe residual "guarda-chuva": as amostras auditadas tratam de processo penal, juizados cíveis e emendas constitucionais — sobrepõe-se a Direito Penal, Direito Civil e Administração Pública. F1 0,145 na v2 (o pior do relatório). |

A exclusão foi preferida à fusão porque cada um desses temas se espalha por
*vários* temas mantidos — não existe um destino único correto para a fusão.
**Mantido de propósito**: "Direito e Defesa do Consumidor" (738) tem suporte
modesto mas identidade semântica clara (relações de consumo) e F1 0,60 na v2.

Resultado no desbalanceamento: razão maior/menor classe cai de **293×**
(Comunicações 19.373 / Direito Constitucional 66) para **31,8×** (Saúde
12.111 / Turismo 381). O desbalanceamento restante é real (o Congresso
legisla mais sobre saúde do que sobre turismo) e é tratado no modelo com
`class_weight="balanced"` e seleção por F1-macro — deliberadamente NÃO se
faz undersampling para igualar classes.

### 5. Metadados saneados

746 linhas com `ano == 0` (substitutivos SBT sem ano na origem) viram valor
ausente em vez de um ano inválido; as linhas são mantidas (a ementa é válida).

### 6. Reprodutibilidade estrutural

- `comum.py` é a ÚNICA implementação da montagem do texto, do filtro de
  classes e do split 80/20 (semente 42). Na v2 essas funções eram copiadas em
  4 arquivos com avisos "manter em sincronia"; qualquer divergência quebraria
  silenciosamente a comparabilidade entre SVM, BERT e triagem.
- A validação cruzada usa `StratifiedKFold(shuffle=True, random_state=42)` —
  na v2 os folds sem shuffle herdavam a ordenação temporal do CSV.
- `calibrar_limiar.py` importa o pipeline de `train_classifier.fazer_pipeline`
  em vez de replicar hiperparâmetros à mão (outro "manter em sincronia" da v2).
- Deduplicações são determinísticas (ordenação por `id` antes de `keep=first`).
- `requirements.txt` congela as versões usadas nos artefatos.

## Proveniência

- `data/provenance.json` — gerado a cada `build_dataset.py`: parâmetros da
  execução, versões do ambiente, **cada arquivo de entrada com URL de origem,
  SHA-256, tamanho e data**, contagem ingerida por ano, cada etapa de
  curadoria com linhas antes/depois e exemplos removidos, distribuição final
  por tema e SHA-256 do CSV de saída.
- `outputs/metadados_modelo.json` — gerado a cada `train_classifier.py`:
  SHA-256 do dataset usado (fecha a cadeia dataset→modelo), parâmetros,
  semente, resultados de CV por candidato, modelo vencedor e métricas de
  teste, versões do ambiente.
- O transformer grava o SHA-256 do dataset e a semente no próprio
  `training_report.txt`; a triagem grava semente/folds no `limiar_triagem.json`.

Para reproduzir do zero: mesma versão dos pacotes (`requirements.txt`) +
mesmos arquivos brutos (confira os SHA-256 do `provenance.json`; o portal da
Câmara atualiza os CSVs continuamente, então re-baixar pode mudar os dados —
por isso os hashes registrados são a referência do que foi usado) + rodar os
comandos na ordem acima. Todas as fontes de aleatoriedade usam a semente 42.

## Notas de avaliação

- Métrica de seleção: **F1-macro** (classes desbalanceadas; acurácia pura
  premiaria ignorar classes raras). O relatório também traz acurácia
  balanceada, matriz de confusão completa (`outputs/matriz_confusao.csv`) e
  os pares de temas mais confundidos.
- O conjunto de teste (20%, estratificado, semente 42) é usado **uma única
  vez** por modelo; toda seleção (candidato, limiar da triagem) acontece com
  validação cruzada dentro do treino.
- Métricas da v4 **não são comparáveis** às da v2: o dataset mudou (ver §3).
  Comparações válidas são entre modelos DA v4 (SVM × BERT × triagem), que
  compartilham exatamente o mesmo split via `comum.py`.
- **Split temporal** (`avaliar_split_temporal.py`): além do protocolo
  aleatório, a arquitetura vencedora é reavaliada treinando em 2001–2021 e
  testando em 2022–2026 (mesmo filtro de classes; linhas sem ano excluídas;
  sem nova seleção de modelo). `finetune_transformer.py --split-temporal`
  treina a variante temporal do BERT (GPU/Colab) em
  `modelo_transformer_temporal/` sem sobrescrever o modelo da triagem.

### Resultado da execução de referência (LinearSVC, dataset `f24ec4da5432...`)

| Métrica | v2 (dataset com defeitos) | v4 |
|---|---|---|
| Acurácia | 0,868 | 0,856 |
| Acurácia balanceada | — | 0,836 |
| F1-macro | 0,787 | **0,825** |

A acurácia global caiu levemente (esperado: saíram 16 mil exemplos triviais
de outorga e milhares de duplicatas vazadas entre treino e teste), mas o
F1-macro — a métrica que importa com classes desbalanceadas — **subiu de
0,787 para 0,825**, e nenhuma classe ficou abaixo de F1 0,54 (na v2 havia
classes em 0,145 e 0,370). Os pares ainda confundidos são ambiguidades
semânticas genuínas (Cidades×Viação, Economia×Finanças Públicas,
Consumidor×Indústria/Comércio).

### SVM × BERT × triagem (mesmo teste 80/20, dataset `f24ec4da5432...`)

| Modelo | Acurácia | Acur. balanceada | F1-macro | Uso do BERT |
|---|---|---|---|---|
| TF-IDF + LinearSVC | 0,856 | 0,836 | 0,825 | 0% |
| BERTimbau fine-tunado (Colab) | 0,858 | 0,852 | 0,832 | 100% |
| **Triagem (limiar calibrado 0,85)** | **0,865** | 0,854 | **0,840** | 26,8% |

O BERT ganha pouco no agregado, mas os erros dos dois modelos são
complementares: os maiores ganhos do BERT estão nas classes ambíguas
(Consumidor +0,080 de F1). A triagem explora isso escalando só os casos de
margem baixa do SVM: nos 26,8% escalados a arbitragem entre os top-3 sobe a
acurácia local de 0,595 para 0,629, e o sistema completo supera os dois
modelos isolados. A sensibilidade ao limiar é plana entre ~9% e ~31% de
escalonamento (detalhes em `outputs/triagem/relatorio_triagem.txt`).

### Split temporal (treino 2001–2021, teste 2022–2026; todos os modelos)

| Modelo | Acurácia | Acur. balanceada | F1-macro | Uso do BERT |
|---|---|---|---|---|
| TF-IDF + LinearSVC | 0,890 | 0,836 | 0,821 | 0% |
| BERTimbau temporal (Colab, `--split-temporal`) | 0,902 | 0,863 | 0,839 | 100% |
| Triagem temporal (limiar calibrado 0,95) | 0,903 | 0,857 | 0,840 | 28,8% |

- **SVM**: agregado praticamente estável vs. split aleatório (F1-macro 0,821
  vs 0,825; acurácia balanceada idêntica) — o vazamento futuro→passado do
  split aleatório inflava pouco. A acurácia sobe por composição (a pauta
  recente concentra-se em Saúde e Agricultura, temas de F1 alto). Mas há
  deriva real por classe: Cidades 0,827→0,415 e Economia 0,738→0,445
  (conteúdo), enquanto a prevalência muda forte (Saúde 11%→21%, Agricultura
  1,5%→9,7%, Economia 5,3%→1,0%).
- **BERT**: a vantagem sobre o SVM quase triplica sob deriva (+1,8 p.p. de
  F1-macro vs +0,7 no aleatório; ganha em 23/28 classes), com os maiores
  ganhos nas classes atingidas pela mudança de vocabulário — mas Cidades
  (0,435) e Economia (0,469) continuam quebradas para ambos.
- **Triagem**: a calibração temporal escolhe limiar maior (0,95, escalando
  32,7% do treino vs 28,0% no aleatório — a deriva comprime as margens do
  SVM). No teste, empata com o BERT isolado usando-o em só 28,8% dos casos
  (escalonados: 0,678→0,722).

Detalhes em `outputs/relatorio_split_temporal.txt` e
`outputs/triagem/relatorio_triagem_temporal.txt`.
