"""
Núcleo compartilhado do sistema de triagem em dois estágios.

Arquitetura:
 - Estágio 1 (barato, ~microssegundos): o LinearSVC salvo em
   ../modelo_tema.joblib classifica a ementa e mede a MARGEM de confiança
   (diferença entre o score da 1ª e da 2ª classe no decision_function).
 - Margem >= limiar  -> a predição do SVM é aceita como final.
 - Margem <  limiar  -> o caso é escalado ao ÁRBITRO: o BERTimbau fine-tunado
   (../modelo_transformer/), restrito a decidir apenas entre os TOP_K
   candidatos apontados pelo SVM. Restringir a decisão aos candidatos evita
   que o árbitro "invente" uma classe fora da dúvida real e concentra sua
   capacidade semântica exatamente na ambiguidade detectada.

O limiar é calibrado por calibrar_limiar.py (validação cruzada no treino,
sem tocar no teste) e persistido em limiar_triagem.json.

Os módulos irmãos (calibrar_limiar.py, avaliar_triagem.py, prever_triagem.py)
importam este arquivo; ele não é um script executável.
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

DIR_TRIAGEM = os.path.dirname(os.path.abspath(__file__))
DIR_V2 = os.path.dirname(DIR_TRIAGEM)

ARQUIVO_DATASET = os.path.join(DIR_V2, "dataset_temas_camara.csv")
ARQUIVO_MODELO_SVM = os.path.join(DIR_V2, "modelo_tema.joblib")
DIR_MODELO_BERT = os.path.join(DIR_V2, "modelo_transformer")
ARQUIVO_LIMIAR = os.path.join(DIR_TRIAGEM, "limiar_triagem.json")

SEMENTE = 42          # mesma semente de train_classifier.py / finetune_transformer.py
MIN_POR_CLASSE = 20   # mesmo filtro de classes raras dos treinos
MAX_TOKENS = 256      # mesmo comprimento usado no fine-tune
TOP_K = 3             # candidatos do estágio 1 entregues ao árbitro
LIMIAR_PADRAO = 0.5   # usado apenas se limiar_triagem.json não existir


def configurar_stdout():
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def montar_texto(df):
    """Idêntico a train_classifier.py: ementa + ementa_detalhada quando agrega."""
    ementa = df["ementa"].fillna("").str.strip()
    detalhada = df["ementa_detalhada"].fillna("").str.strip()
    usar_detalhada = (detalhada != "") & (detalhada != ementa)
    return (ementa + " " + detalhada.where(usar_detalhada, "")).str.strip()


def carregar_splits(min_por_classe=MIN_POR_CLASSE):
    """Reproduz exatamente o split 80/20 usado nos dois treinos (mesma semente,
    mesmo filtro), garantindo que o teste continue sendo o mesmo conjunto
    nunca visto por nenhum dos modelos."""
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(ARQUIVO_DATASET)
    df["texto"] = montar_texto(df)
    df = df[df["texto"] != ""]

    contagem = df["tema"].value_counts()
    df = df[df["tema"].isin(contagem[contagem >= min_por_classe].index)]

    return train_test_split(
        df["texto"], df["tema"], test_size=0.2, stratify=df["tema"], random_state=SEMENTE
    )


def ler_limiar():
    if os.path.exists(ARQUIVO_LIMIAR):
        with open(ARQUIVO_LIMIAR, "r", encoding="utf-8") as f:
            return json.load(f)["limiar"]
    return LIMIAR_PADRAO


class Estagio1:
    """SVM + margem de confiança. Vetoriza uma vez e devolve predição,
    margem e os TOP_K candidatos por texto."""

    def __init__(self):
        self.pipeline = joblib.load(ARQUIVO_MODELO_SVM)
        self.classes = np.asarray(self.pipeline.classes_)

    def analisar(self, textos):
        scores = self.pipeline.decision_function(list(textos))
        ordem = np.argsort(-scores, axis=1)
        top1 = ordem[:, 0]
        top2 = ordem[:, 1]
        n = np.arange(len(textos))
        return pd.DataFrame({
            "predicao_svm": self.classes[top1],
            "margem": scores[n, top1] - scores[n, top2],
            "candidatos": [list(self.classes[ordem[i, :TOP_K]]) for i in n],
        })


class Arbitro:
    """BERTimbau restrito aos candidatos do estágio 1.

    Para cada texto escalado, calcula os logits das 30 classes mas decide
    apenas entre os candidatos recebidos, com softmax renormalizado sobre eles.
    Import de torch/transformers é adiado para cá: quem nunca escala um caso
    não paga o custo de carregar o modelo.
    """

    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not os.path.isdir(DIR_MODELO_BERT):
            sys.exit(
                f"Árbitro indisponível: {DIR_MODELO_BERT} não existe.\n"
                "Treine o transformer (ver README_transformer.md) e copie a pasta para cá."
            )
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(DIR_MODELO_BERT)
        self.modelo = AutoModelForSequenceClassification.from_pretrained(DIR_MODELO_BERT)
        self.modelo.eval()
        self.label2id = self.modelo.config.label2id

    def decidir(self, textos, candidatos_por_texto, batch=32, progresso=False):
        """Retorna (rotulos, probabilidades) — a escolha entre os candidatos
        e a probabilidade renormalizada dessa escolha."""
        torch = self._torch
        textos = list(textos)
        rotulos, probs = [], []
        for inicio in range(0, len(textos), batch):
            lote = textos[inicio:inicio + batch]
            entradas = self.tokenizer(
                lote, truncation=True, padding=True, max_length=MAX_TOKENS,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self.modelo(**entradas).logits
            for j, cands in enumerate(candidatos_por_texto[inicio:inicio + batch]):
                ids = [self.label2id[c] for c in cands]
                logits_cands = logits[j, ids]
                p = torch.softmax(logits_cands, dim=-1).numpy()
                vencedor = int(np.argmax(p))
                rotulos.append(cands[vencedor])
                probs.append(float(p[vencedor]))
            if progresso and (inicio // batch) % 20 == 0:
                print(f"  árbitro: {min(inicio + batch, len(textos))}/{len(textos)} textos...")
        return np.asarray(rotulos), np.asarray(probs)


class ClassificadorTriagem:
    """Sistema completo: estágio 1 sempre; árbitro só abaixo do limiar."""

    def __init__(self, limiar=None):
        self.limiar = ler_limiar() if limiar is None else limiar
        self.estagio1 = Estagio1()
        self._arbitro = None  # carregado sob demanda

    @property
    def arbitro(self):
        if self._arbitro is None:
            self._arbitro = Arbitro()
        return self._arbitro

    def prever(self, textos, progresso=False):
        """DataFrame com: predicao_final, estagio ('svm'|'arbitro'), margem,
        predicao_svm, candidatos, prob_arbitro (NaN quando não escalado)."""
        analise = self.estagio1.analisar(textos)
        analise["estagio"] = np.where(analise["margem"] >= self.limiar, "svm", "arbitro")
        analise["predicao_final"] = analise["predicao_svm"]
        analise["prob_arbitro"] = np.nan

        escalados = analise.index[analise["estagio"] == "arbitro"]
        if len(escalados):
            textos_esc = [list(textos)[i] for i in escalados]
            cands_esc = [analise.at[i, "candidatos"] for i in escalados]
            rotulos, probs = self.arbitro.decidir(textos_esc, cands_esc, progresso=progresso)
            analise.loc[escalados, "predicao_final"] = rotulos
            analise.loc[escalados, "prob_arbitro"] = probs
        return analise
