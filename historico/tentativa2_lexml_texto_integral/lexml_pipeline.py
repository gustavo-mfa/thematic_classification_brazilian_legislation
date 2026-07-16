"""
Pipeline v1: constrói o dataset {id, tema, texto_integral} partindo diretamente
da infraestrutura LexML/Senado, em vez de tentar rastrear proposições da Câmara
até a norma gerada (abordagem da v0_concept, que se mostrou pouco confiável
para recuperar o vínculo proposição -> lei e o texto integral).

Fluxo:
 1. Enumeração: lista todas as normas (Lei Ordinária e Lei Complementar) de cada
    ano diretamente no acervo de legislação do Senado (mesma base que alimenta o
    LexML), via GET /dadosabertos/legislacao/lista?ano=X&tipo=Y.
 2. Detalhe + tema: para cada norma, busca ementa, situação e, principalmente,
    a <indexacao> -- os termos de indexação/assunto atribuídos pela biblioteca
    legislativa do Senado, usados aqui como rótulo de tema (substitui o "tema"
    da Câmara, que só existia para a proposição original e não para a lei).
 3. Texto integral: resolve a URN LexML da norma (retornada no próprio detalhe)
    para obter a página de referência do LexML, de onde se extrai o link da
    publicação original no Legin (Câmara), cujo HTML contém o texto estruturado
    completo da norma em um <div class="textoNorma">.

Todas as respostas brutas são cacheadas em dados_camara/ para permitir reexecução
sem repetir requisições de rede.
"""
import json
import os
import re
import time
import unicodedata
import xml.etree.ElementTree as ET

import pandas as pd
import requests

DIRETORIO_DADOS = "dados_camara"
DIR_LISTA = os.path.join(DIRETORIO_DADOS, "lexml_lista")
DIR_DETALHE = os.path.join(DIRETORIO_DADOS, "lexml_detalhe")
DIR_TEXTO = os.path.join(DIRETORIO_DADOS, "lexml_texto")

URL_LISTA = "https://legis.senado.leg.br/dadosabertos/legislacao/lista"
URL_DETALHE = "https://legis.senado.leg.br/dadosabertos/legislacao/{tipo}/{numero}/{ano}"
URL_RESOLVEDOR_URN = "http://www.lexml.gov.br/urn/{urn}"

TIPOS_NORMA = ["lei", "lcp"]  # Lei Ordinária e Lei Complementar (mesmo escopo de norma final da v0_concept)

HEADERS = {"Accept": "application/xml"}

PADRAO_ALTERACAO = re.compile(r'^(altera|acrescenta|modifica|d[aá] nova reda[cç][aã]o|revoga)', re.IGNORECASE)
PADRAO_LINK_LEGIN = re.compile(
    r'https?://www2\.camara\.(?:leg|gov)\.br/legin/fed/[^"\s<>]*publicacaooriginal[^"\s<>]*\.html'
)


def _get_com_retry(url, max_tentativas=4, timeout=30, **kwargs):
    for tentativa in range(1, max_tentativas + 1):
        try:
            res = requests.get(url, timeout=timeout, **kwargs)
            if res.status_code == 200:
                return res
            if res.status_code == 404:
                return None
        except requests.exceptions.RequestException:
            pass
        if tentativa < max_tentativas:
            time.sleep(2 ** tentativa)
    return None


def _cache_json(path, obtain_fn):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    dados = obtain_fn()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False)
    return dados


def classificar_natureza_norma(ementa):
    if not isinstance(ementa, str):
        return "originaria"
    return "alteradora" if PADRAO_ALTERACAO.search(ementa.strip()) else "originaria"


def listar_normas_do_ano(ano, tipo):
    """Fase 1: enumera as normas publicadas em um ano, direto do acervo do Senado."""
    cache_path = os.path.join(DIR_LISTA, f"{tipo}-{ano}.json")

    def _buscar():
        res = _get_com_retry(URL_LISTA, params={"ano": ano, "tipo": tipo}, headers=HEADERS)
        if res is None:
            return []
        root = ET.fromstring(res.content)
        normas = []
        for doc in root.findall(".//documento"):
            normas.append({
                "id_senado": doc.findtext("id") or doc.get("id"),
                "tipo": tipo,
                "numero": doc.findtext("numero"),
                "ano": ano,
                "norma": doc.findtext("norma"),
                "ementa": doc.findtext("ementa"),
                "data_assinatura": doc.findtext("dataassinatura"),
            })
        return normas

    return _cache_json(cache_path, _buscar)


def obter_detalhe_norma(tipo, numero, ano):
    """Fase 2: ementa, situação, tema (indexação) e URN da norma."""
    cache_path = os.path.join(DIR_DETALHE, f"{tipo}-{numero}-{ano}.json")

    def _buscar():
        url = URL_DETALHE.format(tipo=tipo, numero=numero, ano=ano)
        res = _get_com_retry(url, headers=HEADERS)
        if res is None:
            return None
        root = ET.fromstring(res.content)
        doc = root.find(".//documento")
        if doc is None:
            return None
        identificacao = doc.find("identificacao")
        frases_indexacao = [
            (f.text or "").strip(" .")
            for f in doc.findall(".//indexacao/frase")
        ]
        termos_tema = [t.strip() for frase in frases_indexacao for t in frase.split(",") if t.strip()]
        url_documento = identificacao.findtext("urlDocumento") if identificacao is not None else None
        urn = None
        if url_documento and "urn=" in url_documento:
            urn = url_documento.split("urn=", 1)[1]
        return {
            "ementa": doc.findtext("ementa"),
            "situacao": identificacao.findtext("situacao") if identificacao is not None else None,
            "tema": "|".join(dict.fromkeys(termos_tema)) if termos_tema else None,
            "urn_lex": urn,
        }

    return _cache_json(cache_path, _buscar)


def obter_texto_integral(urn):
    """Fase 3: resolve a URN no LexML, localiza o link do Legin e extrai o texto integral."""
    cache_path = os.path.join(DIR_TEXTO, f"{urn.replace(':', '_').replace(';', '_')}.json")

    def _buscar():
        res_urn = _get_com_retry(URL_RESOLVEDOR_URN.format(urn=urn))
        if res_urn is None:
            return {"link_legin": None, "texto_integral": None}

        conteudo_urn = unicodedata.normalize("NFKD", res_urn.content.decode("utf-8", errors="replace"))
        m_link = PADRAO_LINK_LEGIN.search(conteudo_urn)
        if not m_link:
            return {"link_legin": None, "texto_integral": None}
        link_legin = m_link.group(0).replace("&amp;", "&")

        res_legin = _get_com_retry(link_legin)
        if res_legin is None:
            return {"link_legin": link_legin, "texto_integral": None}

        conteudo_legin = unicodedata.normalize("NFKD", res_legin.content.decode("utf-8", errors="replace"))
        m_texto = re.search(
            r'<div class="textoNorma"[^>]*>(.*?)<div class="rodapeTexto"', conteudo_legin, re.DOTALL
        )
        if not m_texto:
            return {"link_legin": link_legin, "texto_integral": None}

        texto = re.sub(r"<[^>]+>", " ", m_texto.group(1))
        texto = re.sub(r"&nbsp;", " ", texto)
        texto = re.sub(r"\s+", " ", texto).strip()
        return {"link_legin": link_legin, "texto_integral": texto}

    return _cache_json(cache_path, _buscar)


def executar_pipeline(ano_inicio, ano_fim, pausa=0.2):
    for diretorio in (DIRETORIO_DADOS, DIR_LISTA, DIR_DETALHE, DIR_TEXTO):
        os.makedirs(diretorio, exist_ok=True)

    linhas = []
    for ano in range(ano_inicio, ano_fim + 1):
        for tipo in TIPOS_NORMA:
            normas = listar_normas_do_ano(ano, tipo)
            print(f"--- {ano}/{tipo}: {len(normas)} normas encontradas ---")

            for norma in normas:
                detalhe = obter_detalhe_norma(tipo, norma["numero"], ano)
                time.sleep(pausa)
                if not detalhe or not detalhe.get("urn_lex"):
                    continue

                texto = obter_texto_integral(detalhe["urn_lex"])
                time.sleep(pausa)

                ementa = detalhe.get("ementa") or norma.get("ementa")
                linhas.append({
                    "id": detalhe["urn_lex"],
                    "id_senado": norma["id_senado"],
                    "tema": detalhe.get("tema"),
                    "texto_integral": texto.get("texto_integral"),
                    "ementa": ementa,
                    "natureza_norma": classificar_natureza_norma(ementa),
                    "tipo_norma": tipo,
                    "numero": norma["numero"],
                    "ano": ano,
                    "data_assinatura": norma["data_assinatura"],
                    "situacao": detalhe.get("situacao"),
                    "urn_lex": detalhe["urn_lex"],
                    "link_texto_integral": texto.get("link_legin"),
                })

    df = pd.DataFrame(linhas)
    # xlsx trunca células com mais de 32767 caracteres, o que corrompe silenciosamente
    # o texto integral das normas maiores; CSV não tem esse limite.
    df.to_csv("padrao_ouro_lexml.csv", index=False, encoding="utf-8")

    n_com_texto = df["texto_integral"].notna().sum() if not df.empty else 0
    print(f"Total de normas processadas: {len(df)}. Com texto integral recuperado: {n_com_texto}.")
    print("Exportação concluída em padrao_ouro_lexml.csv.")


if __name__ == "__main__":
    executar_pipeline(2021, 2022)
