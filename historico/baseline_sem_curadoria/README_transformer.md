# Fine-tune do BERTimbau (`finetune_transformer.py`)

O treino **não roda nesta máquina** (sem GPU). O script aborta sem CUDA de propósito.
Duas opções para treinar; a inferência depois roda em qualquer lugar (CPU serve).

O split de teste é idêntico ao do `train_classifier.py` (mesma semente, mesmo filtro),
então as métricas saem diretamente comparáveis com o LinearSVC (F1-macro 0.802 / acurácia 0.892).

## Opção A — Google Colab (gratuito)

1. Abra <https://colab.research.google.com>, crie um notebook novo.
2. Menu **Runtime → Change runtime type → T4 GPU** e salve.
3. Faça upload de dois arquivos para a sessão (ícone de pasta na barra lateral → upload):
   - `finetune_transformer.py`
   - `dataset_temas_camara.csv`
4. Em células do notebook, execute:

   ```
   !pip -q install transformers
   ```
   (torch, pandas e scikit-learn já vêm instalados no Colab)

   ```
   !python finetune_transformer.py --treinar
   ```

   Duração típica no T4: ~30–45 min (3 épocas, batch 16). Se estourar memória,
   use `--batch 8`.

5. Ao final, compacte e baixe a pasta do modelo:

   ```
   !zip -r modelo_transformer.zip modelo_transformer -x "modelo_transformer/checkpoints/*"
   ```

   Baixe `modelo_transformer.zip` pela barra lateral (ou copie para o Drive:
   `from google.colab import drive; drive.mount('/content/drive')` e `!cp ...`).

6. Na sua máquina, extraia o zip dentro de `v2_camara/` (deve resultar em
   `v2_camara/modelo_transformer/` contendo `model.safetensors`, `config.json`,
   arquivos do tokenizer e `training_report.txt`).

   Atenção: a sessão gratuita do Colab expira e apaga os arquivos — baixe o zip
   antes de fechar.

## Opção B — outra máquina com GPU NVIDIA

1. Copie `finetune_transformer.py` e `dataset_temas_camara.csv` para o mesmo diretório lá.
2. Instale as dependências (CUDA já configurado):

   ```
   pip install torch transformers pandas scikit-learn
   ```

3. `python finetune_transformer.py --treinar`
4. Copie a pasta `modelo_transformer/` gerada de volta para `v2_camara/`
   (a subpasta `checkpoints/` pode ser descartada).

## Usando como classificador (nesta máquina, CPU)

Requer `pip install torch transformers` (a versão CPU do torch basta) e a pasta
`modelo_transformer/` no lugar.

```
python finetune_transformer.py --predict "Altera o Código Penal para agravar as penas de estelionato eletrônico."
python finetune_transformer.py --interativo
```

Saída: tema previsto + top-3 com probabilidades (softmax), análogo ao `predict_tema.py`.

## Hiperparâmetros

| flag | padrão | nota |
|---|---|---|
| `--epocas` | 3 | 2–4 é o usual em fine-tune; mais que isso tende a sobreajustar |
| `--batch` | 16 | reduza para 8 se faltar VRAM |
| `--min-por-classe` | 20 | igual ao train_classifier.py |
| `--sem-pesos` | off | desliga a loss balanceada por classe |
| `--force-cpu` | off | só para depuração; treino em CPU leva horas |
