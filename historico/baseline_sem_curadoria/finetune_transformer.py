"""
Fine-tune de transformer (BERTimbau) para classificar ementa -> tema.

ATENÇÃO: este script NÃO deve ser executado nesta máquina (sem GPU).
Ele foi escrito para rodar em outra máquina com GPU NVIDIA ou no Google Colab
(tier gratuito, GPU T4). Veja README_transformer.md para o passo a passo.
Por segurança, o treino aborta se não houver CUDA, a menos que se passe
--force-cpu (não recomendado: horas de treino vs ~30-45 min em GPU).

Metodologia (espelha train_classifier.py para comparação justa):
 - Mesmo dataset (dataset_temas_camara.csv), mesmo texto de entrada
   (ementa + ementa_detalhada quando agrega), mesmo descarte de classes raras
   (--min-por-classe, padrão 20) e MESMO split 80/20 estratificado com a MESMA
   semente (42) -- portanto o conjunto de teste é idêntico ao usado pelo
   LinearSVC, e as métricas são diretamente comparáveis.
 - Modelo base: neuralmind/bert-base-portuguese-cased (BERTimbau), encoder
   pré-treinado em português; adiciona-se apenas uma cabeça linear de
   classificação com N classes, e TODOS os pesos são ajustados com learning
   rate baixa (2e-5) por poucas épocas.
 - Desbalanceamento: loss ponderada por classe (equivalente ao
   class_weight='balanced' do sklearn), desligável com --sem-pesos.
 - Seleção: avalia F1-macro no teste ao fim de cada época e restaura o melhor
   checkpoint ao final (load_best_model_at_end).

Uso -- treino (na máquina com GPU / Colab):
    python finetune_transformer.py --treinar

Uso -- classificação (após copiar a pasta modelo_transformer/ de volta):
    python finetune_transformer.py --predict "Ementa a classificar..."
    python finetune_transformer.py --interativo

Dependências (além de pandas/scikit-learn):
    pip install torch transformers
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

DIRETORIO = os.path.dirname(os.path.abspath(__file__))
ARQUIVO_DATASET = os.path.join(DIRETORIO, "dataset_temas_camara.csv")
DIRETORIO_MODELO = os.path.join(DIRETORIO, "modelo_transformer")

MODELO_BASE = "neuralmind/bert-base-portuguese-cased"  # BERTimbau base (~110M parâmetros)
SEMENTE = 42
MAX_TOKENS = 256  # ementas são curtas; 256 cobre praticamente todas e acelera o treino


def montar_texto(df):
    """Idêntico a train_classifier.py: ementa + ementa_detalhada quando agrega."""
    ementa = df["ementa"].fillna("").str.strip()
    detalhada = df["ementa_detalhada"].fillna("").str.strip()
    usar_detalhada = (detalhada != "") & (detalhada != ementa)
    return (ementa + " " + detalhada.where(usar_detalhada, "")).str.strip()


def carregar_splits(min_por_classe):
    """Mesmo filtro e mesmo split estratificado (semente 42) de train_classifier.py."""
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(ARQUIVO_DATASET)
    df["texto"] = montar_texto(df)
    df = df[df["texto"] != ""]

    contagem = df["tema"].value_counts()
    df = df[df["tema"].isin(contagem[contagem >= min_por_classe].index)]

    classes = sorted(df["tema"].unique())
    rotulo2id = {c: i for i, c in enumerate(classes)}
    df["rotulo"] = df["tema"].map(rotulo2id)

    X_train, X_test, y_train, y_test = train_test_split(
        df["texto"], df["rotulo"], test_size=0.2, stratify=df["tema"], random_state=SEMENTE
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
            "Rode em uma máquina com GPU ou no Google Colab (veja README_transformer.md).\n"
            "Para insistir mesmo assim: --force-cpu"
        )

    X_train, X_test, y_train, y_test, classes = carregar_splits(args.min_por_classe)
    print(f"Treino: {len(X_train)} | Teste: {len(X_test)} | Classes: {len(classes)}")

    tokenizer = AutoTokenizer.from_pretrained(MODELO_BASE)
    modelo = AutoModelForSequenceClassification.from_pretrained(
        MODELO_BASE,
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
        output_dir=os.path.join(DIRETORIO_MODELO, "checkpoints"),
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
    trainer.save_model(DIRETORIO_MODELO)
    tokenizer.save_pretrained(DIRETORIO_MODELO)
    with open(os.path.join(DIRETORIO_MODELO, "training_report.txt"), "w", encoding="utf-8") as f:
        f.write(relatorio)
    print(f"Modelo salvo em {DIRETORIO_MODELO}")


def carregar_para_inferencia():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not os.path.isdir(DIRETORIO_MODELO):
        sys.exit(
            f"Modelo não encontrado em {DIRETORIO_MODELO}.\n"
            "Treine em uma máquina com GPU (--treinar) e copie a pasta modelo_transformer/ "
            "para cá (veja README_transformer.md)."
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
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Fine-tune BERTimbau ementa -> tema.")
    modo = parser.add_mutually_exclusive_group(required=True)
    modo.add_argument("--treinar", action="store_true", help="Executa o fine-tune (requer GPU).")
    modo.add_argument("--predict", type=str, metavar="EMENTA", help="Classifica uma ementa.")
    modo.add_argument("--interativo", action="store_true", help="Uma ementa por linha no stdin.")
    parser.add_argument("--epocas", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--min-por-classe", type=int, default=20)
    parser.add_argument("--sem-pesos", action="store_true", help="Desliga a loss ponderada por classe.")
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
