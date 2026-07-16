"""
Fine-tune de transformer (BERTimbau) para classificar ementa -> tema (v4).

ATENÇÃO: este script NÃO deve ser executado nesta máquina (sem GPU).
Ele foi escrito para rodar em outra máquina com GPU NVIDIA ou no Google Colab
(tier gratuito, GPU T4). Por segurança, o treino aborta se não houver CUDA,
a menos que se passe --force-cpu (não recomendado).

Para rodar no Colab, use pipeline/colab_finetune.ipynb ou suba a pasta
pipeline/ contendo pelo menos:
    comum.py, finetune_transformer.py, data/dataset_temas_v4.csv
e execute:  python finetune_transformer.py --treinar
Depois copie outputs/modelo_transformer/ de volta para esta máquina --
a inferência (--predict / --interativo) e a triagem funcionam em CPU.

Comparabilidade: o filtro de classes, a montagem do texto e o split 80/20
estratificado vêm de comum.carregar_splits -- exatamente o mesmo código usado
por train_classifier.py, portanto o conjunto de teste é idêntico ao do SVM e
as métricas são diretamente comparáveis.

Dependências (além de pandas/scikit-learn):  pip install torch transformers
"""
import argparse
import json
import os
import sys
import time

# --- Configuração do download do Hugging Face Hub (LER ANTES DE MEXER) ---
# Precisa acontecer ANTES de qualquer import de transformers/huggingface_hub.
# O backend Xet (padrão nas versões recentes do hub) trava com frequência no
# Colab: a barra fica presa num percentual qualquer do pytorch_model.bin
# ("58% 256M/438M") indefinidamente. Desligamos o Xet (volta o HTTP clássico,
# que retoma download parcial) e limitamos o tempo sem dados para que uma
# conexão morta vire erro -- e o retry de baixar_modelo_base() retome do
# ponto em que parou, em vez de pendurar a sessão.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import numpy as np

from comum import (
    ANO_CORTE_TEMPORAL, ARQUIVO_DATASET, DIR_OUTPUTS, MAX_TOKENS,
    MIN_POR_CLASSE, SEMENTE, TEST_SIZE, carregar_dataset, configurar_stdout,
    info_ambiente, sha256_arquivo,
)

DIRETORIO_MODELO = os.path.join(DIR_OUTPUTS, "modelo_transformer")
MODELO_BASE = "neuralmind/bert-base-portuguese-cased"  # BERTimbau base (~110M parâmetros)


def baixar_modelo_base(tentativas=5):
    """Pré-baixa o BERTimbau para o cache local com retomada e novas
    tentativas, devolvendo o caminho local a usar no from_pretrained.

    Só os arquivos PyTorch/tokenizer são baixados (allow_patterns): o repo do
    BERTimbau não tem safetensors, e sem o filtro o snapshot traria também os
    pesos TensorFlow (tf_model.h5, ~530 MB) e Flax à toa. Download parcial
    fica no cache, então cada nova tentativa continua de onde parou -- é isso,
    junto com HF_HUB_DOWNLOAD_TIMEOUT, que destrava o cenário 'barra presa em
    58% no Colab'."""
    from huggingface_hub import snapshot_download

    for tentativa in range(1, tentativas + 1):
        try:
            return snapshot_download(
                MODELO_BASE,
                allow_patterns=["config.json", "pytorch_model.bin", "vocab.txt",
                                "tokenizer*", "special_tokens_map.json",
                                "added_tokens.json"],
                max_workers=1,
            )
        except Exception as erro:
            if tentativa == tentativas:
                raise
            print(f"Download interrompido ({type(erro).__name__}: {erro}); "
                  f"retomando -- tentativa {tentativa + 1}/{tentativas}...")
            time.sleep(10)


def carregar_splits_rotulados(min_por_classe, split_temporal=False):
    """Mesmo split de comum.carregar_splits (ou carregar_splits_temporais,
    com --split-temporal), com os temas codificados em ids inteiros
    (exigência da cabeça de classificação do transformer)."""
    from sklearn.model_selection import train_test_split

    df = carregar_dataset(min_por_classe)
    classes = sorted(df["tema"].unique())
    rotulo2id = {c: i for i, c in enumerate(classes)}
    df["rotulo"] = df["tema"].map(rotulo2id)

    if split_temporal:
        # mesmas partições de comum.carregar_splits_temporais
        df = df[df["ano"].notna()]
        treino = df[df["ano"] <= ANO_CORTE_TEMPORAL]
        teste = df[df["ano"] > ANO_CORTE_TEMPORAL]
        return (treino["texto"], teste["texto"],
                treino["rotulo"], teste["rotulo"], classes)

    # stratify=df['tema'] com a mesma semente => mesmas partições de comum.py
    X_train, X_test, y_train, y_test = train_test_split(
        df["texto"], df["rotulo"], test_size=TEST_SIZE, stratify=df["tema"],
        random_state=SEMENTE,
    )
    return X_train, X_test, y_train, y_test, classes


def treinar(args):
    import torch
    from torch.utils.data import Dataset
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    from sklearn.utils.class_weight import compute_class_weight
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    if not torch.cuda.is_available() and not args.force_cpu:
        sys.exit(
            "Nenhuma GPU CUDA detectada. Este treino é pesado demais para CPU.\n"
            "Rode em uma máquina com GPU ou no Google Colab.\n"
            "Para insistir mesmo assim: --force-cpu"
        )

    X_train, X_test, y_train, y_test, classes = carregar_splits_rotulados(
        args.min_por_classe, split_temporal=args.split_temporal)
    # O modelo temporal vai para uma pasta própria: não sobrescreve o modelo
    # do split aleatório usado pela triagem.
    dir_modelo = DIRETORIO_MODELO + ("_temporal" if args.split_temporal else "")
    descricao_split = (f"temporal (treino <= {ANO_CORTE_TEMPORAL} < teste)"
                       if args.split_temporal else "aleatório estratificado 80/20")
    print(f"Split: {descricao_split}")
    print(f"Treino: {len(X_train)} | Teste: {len(X_test)} | Classes: {len(classes)}")
    print(f"Dataset SHA-256: {sha256_arquivo(ARQUIVO_DATASET)}")

    caminho_base = baixar_modelo_base()
    tokenizer = AutoTokenizer.from_pretrained(caminho_base)
    modelo = AutoModelForSequenceClassification.from_pretrained(
        caminho_base,
        num_labels=len(classes),
        id2label={i: c for i, c in enumerate(classes)},
        label2id={c: i for i, c in enumerate(classes)},
    )

    class DatasetEmentas(Dataset):
        def __init__(self, textos, rotulos):
            self.encodings = tokenizer(
                list(textos), truncation=True, padding=True, max_length=MAX_TOKENS
            )
            self.rotulos = list(rotulos)

        def __len__(self):
            return len(self.rotulos)

        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
            item["labels"] = torch.tensor(self.rotulos[idx])
            return item

    ds_train = DatasetEmentas(X_train, y_train)
    ds_test = DatasetEmentas(X_test, y_test)

    # Loss ponderada por classe (análogo ao class_weight='balanced' do sklearn)
    pesos = None
    if not args.sem_pesos:
        pesos = torch.tensor(
            compute_class_weight("balanced", classes=np.arange(len(classes)), y=np.array(y_train)),
            dtype=torch.float,
        )

    class TrainerPonderado(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss_fn = torch.nn.CrossEntropyLoss(
                weight=pesos.to(outputs.logits.device) if pesos is not None else None
            )
            loss = loss_fn(outputs.logits, labels)
            return (loss, outputs) if return_outputs else loss

    def metricas(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro"),
        }

    training_args = TrainingArguments(
        output_dir=os.path.join(dir_modelo, "checkpoints"),
        num_train_epochs=args.epocas,
        learning_rate=2e-5,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch * 2,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        logging_steps=100,
        report_to="none",
        seed=SEMENTE,
    )

    trainer = TrainerPonderado(
        model=modelo,
        args=training_args,
        train_dataset=ds_train,
        eval_dataset=ds_test,
        compute_metrics=metricas,
    )
    trainer.train()

    # Avaliação final detalhada com o melhor checkpoint
    logits = trainer.predict(ds_test).predictions
    preds = np.argmax(logits, axis=-1)
    relatorio = classification_report(
        list(y_test), preds, target_names=classes, digits=3, zero_division=0
    )
    print(relatorio)

    # Persiste modelo + tokenizer no formato padrão HuggingFace
    trainer.save_model(dir_modelo)
    tokenizer.save_pretrained(dir_modelo)
    ambiente = info_ambiente()
    with open(os.path.join(dir_modelo, "training_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"Dataset SHA-256: {sha256_arquivo(ARQUIVO_DATASET)}\n"
                f"Semente: {SEMENTE} | min_por_classe: {args.min_por_classe} | "
                f"split: {descricao_split}\n"
                f"Ambiente: {json.dumps(ambiente)}\n\n")
        f.write(relatorio)
    print(f"Modelo salvo em {dir_modelo}")


def carregar_para_inferencia():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not os.path.isdir(DIRETORIO_MODELO):
        sys.exit(
            f"Modelo não encontrado em {DIRETORIO_MODELO}.\n"
            "Treine em uma máquina com GPU (--treinar) e copie a pasta "
            "outputs/modelo_transformer/ para cá."
        )
    tokenizer = AutoTokenizer.from_pretrained(DIRETORIO_MODELO)
    modelo = AutoModelForSequenceClassification.from_pretrained(DIRETORIO_MODELO)
    modelo.eval()
    return tokenizer, modelo, torch


def prever(tokenizer, modelo, torch, ementa, k=3):
    entradas = tokenizer(ementa, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
    with torch.no_grad():
        logits = modelo(**entradas).logits[0]
    probs = torch.softmax(logits, dim=-1).numpy()
    ordem = np.argsort(probs)[::-1][:k]
    print(f'\nEmenta: "{ementa}"')
    print(f"Tema previsto: {modelo.config.id2label[int(ordem[0])]}")
    print("Top 3:")
    for i in ordem:
        print(f"  {probs[i]:6.1%}  {modelo.config.id2label[int(i)]}")


def main():
    configurar_stdout()

    parser = argparse.ArgumentParser(description="Fine-tune BERTimbau ementa -> tema (v4).")
    modo = parser.add_mutually_exclusive_group(required=True)
    modo.add_argument("--treinar", action="store_true", help="Executa o fine-tune (requer GPU).")
    modo.add_argument("--predict", type=str, metavar="EMENTA", help="Classifica uma ementa.")
    modo.add_argument("--interativo", action="store_true", help="Uma ementa por linha no stdin.")
    parser.add_argument("--epocas", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--min-por-classe", type=int, default=MIN_POR_CLASSE)
    parser.add_argument("--sem-pesos", action="store_true", help="Desliga a loss ponderada por classe.")
    parser.add_argument("--split-temporal", action="store_true",
                        help=f"Treina com split temporal (treino <= {ANO_CORTE_TEMPORAL} < teste) "
                             "em vez do aleatório; salva em modelo_transformer_temporal/.")
    parser.add_argument("--force-cpu", action="store_true", help="Permite treinar sem GPU (lento!).")
    args = parser.parse_args()

    if args.treinar:
        treinar(args)
    elif args.predict:
        tokenizer, modelo, torch = carregar_para_inferencia()
        prever(tokenizer, modelo, torch, args.predict)
    else:
        tokenizer, modelo, torch = carregar_para_inferencia()
        print("Modo interativo: digite uma ementa por linha (linha vazia encerra).")
        for linha in sys.stdin:
            linha = linha.strip()
            if not linha:
                break
            prever(tokenizer, modelo, torch, linha)


if __name__ == "__main__":
    main()
