"""
Núcleo compartilhado do sistema de triagem em dois estágios (v4).

Arquitetura:
 - Estágio 1 (barato): o LinearSVC salvo em ../outputs/modelo_tema.joblib
   classifica a ementa e mede a MARGEM de confiança (score da 1ª classe menos
   o da 2ª no decision_function).
 - Margem >= limiar  -> a predição do SVM é aceita como final.
 - Margem <  limiar  -> o caso é escalado ao ÁRBITRO: o BERTimbau fine-tunado
   (../outputs/modelo_transformer/), restrito a decidir apenas entre os TOP_K
   candidatos apontados pelo SVM.

O limiar é calibrado por calibrar_limiar.py (validação cruzada no treino,
sem tocar no teste) e persistido em ../outputs/triagem/limiar_triagem.json.

Diferenças sobre a v2: split/filtro/montagem de texto vêm de comum.py (o
mesmo código dos dois treinos, sem cópias a sincronizar) e todas as saídas
ficam em pipeline/outputs/triagem/.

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
DIR_V4 = os.path.dirname(DIR_TRIAGEM)
sys.path.insert(0, DIR_V4)

from comum import (  # noqa: E402
    DIR_OUTPUTS, MAX_TOKENS, MIN_POR_CLASSE, SEMENTE,
    carregar_splits, carregar_splits_temporais, configurar_stdout,
    info_ambiente,
)

DIR_SAIDA_TRIAGEM = os.path.join(DIR_OUTPUTS, "triagem")

# A triagem existe em duas variantes que espelham os dois protocolos de
# avaliação. A temporal usa o SVM treinado só no passado
# (avaliar_split_temporal.py) e o BERT temporal (finetune_transformer.py
# --split-temporal): misturar artefatos dos dois protocolos reintroduziria
# o vazamento futuro->passado que o split temporal elimina.
ARQUIVO_MODELO_SVM = os.path.join(DIR_OUTPUTS, "modelo_tema.joblib")
ARQUIVO_MODELO_SVM_TEMPORAL = os.path.join(DIR_OUTPUTS, "modelo_tema_temporal.joblib")
DIR_MODELO_BERT = os.path.join(DIR_OUTPUTS, "modelo_transformer")
DIR_MODELO_BERT_TEMPORAL = os.path.join(DIR_OUTPUTS, "modelo_transformer_temporal")
ARQUIVO_LIMIAR = os.path.join(DIR_SAIDA_TRIAGEM, "limiar_triagem.json")
ARQUIVO_LIMIAR_TEMPORAL = os.path.join(DIR_SAIDA_TRIAGEM, "limiar_triagem_temporal.json")

TOP_K = 3             # candidatos do estágio 1 entregues ao árbitro
LIMIAR_PADRAO = 0.5   # usado apenas se limiar_triagem*.json não existir


def arquivo_limiar(temporal=False):
    return ARQUIVO_LIMIAR_TEMPORAL if temporal else ARQUIVO_LIMIAR


def carregar_splits_do_protocolo(temporal=False):
    return carregar_splits_temporais() if temporal else carregar_splits()


def ler_limiar(temporal=False):
    caminho = arquivo_limiar(temporal)
    if os.path.exists(caminho):
        with open(caminho, "r", encoding="utf-8") as f:
            return json.load(f)["limiar"]
    return LIMIAR_PADRAO


class Estagio1:
    """SVM + margem de confiança. Vetoriza uma vez e devolve predição,
    margem e os TOP_K candidatos por texto."""

    def __init__(self, temporal=False):
        caminho = ARQUIVO_MODELO_SVM_TEMPORAL if temporal else ARQUIVO_MODELO_SVM
        if not os.path.exists(caminho):
            origem = ("avaliar_split_temporal.py" if temporal else "train_classifier.py")
            sys.exit(f"Modelo SVM não encontrado em {caminho}. Rode {origem} antes.")
        self.pipeline = joblib.load(caminho)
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

    Para cada texto escalado, calcula os logits de todas as classes mas decide
    apenas entre os candidatos recebidos, com softmax renormalizado sobre eles.
    Import de torch/transformers é adiado para cá: quem nunca escala um caso
    não paga o custo de carregar o modelo.
    """

    def __init__(self, temporal=False):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        diretorio = DIR_MODELO_BERT_TEMPORAL if temporal else DIR_MODELO_BERT
        if not os.path.isdir(diretorio):
            flag = " --split-temporal" if temporal else ""
            sys.exit(
                f"Árbitro indisponível: {diretorio} não existe.\n"
                f"Treine o transformer no dataset v4 (finetune_transformer.py{flag}, "
                f"GPU/Colab) e copie a pasta {os.path.basename(diretorio)}/ para cá."
            )
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(diretorio)
        self.modelo = AutoModelForSequenceClassification.from_pretrained(diretorio)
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

    def __init__(self, limiar=None, temporal=False):
        self.temporal = temporal
        self.limiar = ler_limiar(temporal) if limiar is None else limiar
        self.estagio1 = Estagio1(temporal)
        self._arbitro = None  # carregado sob demanda

    @property
    def arbitro(self):
        if self._arbitro is None:
            self._arbitro = Arbitro(self.temporal)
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
