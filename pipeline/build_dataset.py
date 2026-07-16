"""
Estágio 1 da pipeline: constrói o dataset curado {id, tema, ementa}
a partir dos CSVs anuais do portal de dados abertos da Câmara dos Deputados.

Correções sobre a v2 (cada uma é registrada com contagens em
data/provenance.json e data/relatorio_curadoria.txt):

 1. OUTLIERS / LIXO TEXTUAL. A v2 só descartava ementa vazia; sobreviviam
    ementas-placeholder de 1 caractere ("p", "a" -- uma delas repetida 60x com
    15 temas diferentes) e ementas gigantes (>7.000 caracteres, listas em lote
    de dezenas de autorizações). Agora: descarte de ementas curtas demais
    (< --min-chars OU < 3 palavras OU sem letras) e longas demais
    (> --max-chars, outliers acima do percentil 99.9 da distribuição).

 2. DEDUPLICAÇÃO POR TEXTO (não só por id). Textos idênticos (após
    normalização) apareciam milhares de vezes com ids diferentes, vazando
    entre treino e teste; 575 textos apareciam com temas CONFLITANTES.
    Agora: texto duplicado com mesmo tema -> mantém 1; com temas conflitantes
    -> descarta todas as ocorrências (rótulo irreconciliável).

 3. BOILERPLATE DE OUTORGA DE RADIODIFUSÃO. 16,3 mil atos administrativos de
    outorga/renovação de concessão de rádio e TV (TVR/PDC/PDL/MSC) com texto
    de template quase idêntico inflavam Comunicações a ~6,9x a mediana das
    classes e tornavam a classe trivial (precisão 0.988 na v2), distorcendo o
    balanceamento e as métricas globais. São removidos por padrão
    (--manter-outorgas desliga), reduzindo Comunicações à mesma ordem de
    grandeza das demais classes; projetos de lei que DISCUTEM radiodifusão
    (política setorial) são mantidos.

 4. CURADORIA SEMÂNTICA DE TEMAS. Três temas são excluídos com justificativa
    documentada (ver TEMAS_EXCLUIDOS) por combinação de suporte ínfimo e
    sobreposição semântica com outros temas -- a v2 mantinha, por exemplo,
    "Direito e Justiça" (272 exemplos, F1 0.145) cujos exemplos auditados
    pertencem semanticamente a Direito Penal/Civil/Constitucional.

 5. PROVENIÊNCIA. Cada arquivo de entrada é registrado com URL de origem,
    SHA-256, tamanho e data de modificação; cada etapa de curadoria registra
    linhas antes/depois; parâmetros, versões de ambiente e o SHA-256 do CSV
    final fecham a cadeia (data/provenance.json).

 6. METADADOS SANEADOS: `ano == 0` (substitutivos SBT sem ano na origem) vira
    valor ausente em vez de um ano inválido.

Uso:
    python build_dataset.py                     # anos 2001-2026 (cache atual)
    python build_dataset.py --ano-inicio 2018 --ano-fim 2024
"""
import argparse
import datetime
import os
import re
import time

import pandas as pd
import requests

from comum import (
    ARQUIVO_DATASET, ARQUIVO_PROVENIENCIA, DIR_DADOS_BRUTOS, DIR_DATA,
    configurar_stdout, info_ambiente, normalizar_texto, salvar_json,
    sha256_arquivo,
)

ARQUIVO_RELATORIO = os.path.join(DIR_DATA, "relatorio_curadoria.txt")

URL_PROP = "http://dadosabertos.camara.leg.br/arquivos/proposicoes/csv/proposicoes-{ano}.csv"
URL_TEMA = "http://dadosabertos.camara.leg.br/arquivos/proposicoesTemas/csv/proposicoesTemas-{ano}.csv"

TERMO_LEI = "Transformado em Norma Jurídica"

# --- Curadoria semântica de temas -------------------------------------------
# Temas excluídos do alvo de classificação. Critério: suporte muito baixo E
# sobreposição semântica com temas mantidos (auditoria manual de amostras +
# desempenho na v2). A exclusão é preferível à fusão porque cada um desses
# temas se espalha por VÁRIOS temas mantidos -- não há um único destino correto.
TEMAS_EXCLUIDOS = {
    "Ciências Sociais e Humanas": (
        "3 exemplos em 26 anos; conteúdo heterogêneo (migração, censo, "
        "portarias ministeriais) sem identidade temática própria."
    ),
    "Direito Constitucional": (
        "66 exemplos (~0,06% do dataset); na prática as PECs e matérias "
        "constitucionais são rotuladas pelo tema da MATÉRIA (Direitos Humanos, "
        "Política/Eleições, Processo Legislativo etc.), restando aqui um "
        "resíduo indistinguível -- F1 de 0.37 na v2 com apenas 13 exemplos de "
        "teste confirma que não há sinal aprendível."
    ),
    "Direito e Justiça": (
        "272 exemplos; classe residual 'guarda-chuva' de organização "
        "judiciária: as amostras auditadas tratam de processo penal, juizados "
        "cíveis e emendas constitucionais, sobrepondo-se a Direito Penal e "
        "Processual Penal, Direito Civil e Processual Civil e Administração "
        "Pública. F1 de 0.145 na v2 -- o pior do relatório -- confirma a "
        "indistinguibilidade semântica."
    ),
}
# Mantido de propósito, apesar do suporte modesto (~800): "Direito e Defesa do
# Consumidor" tem identidade semântica clara (relações de consumo) e F1 0.60.

# --- Boilerplate de outorga de radiodifusão ---------------------------------
# Detecta atos administrativos de processamento de outorgas (aprovação,
# renovação, perempção de concessões/permissões/autorizações de rádio e TV),
# gerados a partir de templates. Casa 16,3k linhas, 99,95% delas em
# Comunicações; PLs de política setorial de radiodifusão NÃO casam (não têm o
# verbo de outorga) e são mantidos.
RE_SERVICO = re.compile(r"radiodifus|retransmissao de televisao|servico de televisao")
RE_ACAO = re.compile(
    r"outorga|concess|permiss|autoriza|renova|perempc|caducidade|submete a apreciacao"
)


def extrair_id_da_uri(uri):
    """Extrai o ID numérico do final da URI (ex: .../proposicoes/12345 -> 12345)."""
    try:
        return int(str(uri).strip("/").split("/")[-1])
    except (ValueError, TypeError):
        return None


def baixar_arquivo(url, path, max_tentativas=5, timeout=60):
    """Download com streaming, validação contra Content-Length e retry com backoff."""
    tmp_path = path + ".part"
    for tentativa in range(1, max_tentativas + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout) as res:
                if res.status_code != 200:
                    print(f"  -> Status {res.status_code} para {url}, abortando.")
                    return False
                total_esperado = int(res.headers.get("content-length", 0))
                baixado = 0
                with open(tmp_path, "wb") as f:
                    for chunk in res.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            baixado += len(chunk)
                if total_esperado and baixado != total_esperado:
                    raise IOError(f"Download incompleto: {baixado} de {total_esperado} bytes")
            os.replace(tmp_path, path)
            return True
        except (requests.exceptions.RequestException, IOError) as e:
            print(f"  -> Tentativa {tentativa}/{max_tentativas} falhou ({e}).")
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            if tentativa < max_tentativas:
                espera = 2 ** tentativa
                print(f"     Aguardando {espera}s antes de tentar novamente...")
                time.sleep(espera)
    print(f"  -> Falha definitiva ao baixar {url}.")
    return False


def registrar_fonte(fontes, path, url, baixado_agora):
    fontes.append({
        "arquivo": os.path.basename(path),
        "url_origem": url,
        "sha256": sha256_arquivo(path),
        "bytes": os.path.getsize(path),
        "modificado_em": datetime.datetime.fromtimestamp(
            os.path.getmtime(path)).isoformat(timespec="seconds"),
        "baixado_nesta_execucao": baixado_agora,
    })


def carregar_ano(ano, fontes):
    """Baixa (se necessário) e carrega os dois CSVs de um ano; registra a
    proveniência de cada arquivo; retorna o merge de tema único."""
    file_prop = os.path.join(DIR_DADOS_BRUTOS, f"proposicoes-{ano}.csv")
    file_tema = os.path.join(DIR_DADOS_BRUTOS, f"proposicoesTemas-{ano}.csv")

    for url, path in [(URL_PROP.format(ano=ano), file_prop), (URL_TEMA.format(ano=ano), file_tema)]:
        baixado = False
        if not os.path.exists(path):
            print(f"Baixando {url}...")
            if not baixar_arquivo(url, path):
                return None
            baixado = True
            time.sleep(1)
        registrar_fonte(fontes, path, url, baixado)

    df_p = pd.read_csv(file_prop, sep=";", encoding="utf-8", low_memory=False)
    df_t = pd.read_csv(file_tema, sep=";", encoding="utf-8", low_memory=False)

    # Normalização de IDs (alguns anos só trazem a URI)
    if "idProposicao" not in df_t.columns and "uriProposicao" in df_t.columns:
        df_t["idProposicao"] = df_t["uriProposicao"].apply(extrair_id_da_uri)
    if "id" not in df_p.columns and "uri" in df_p.columns:
        df_p["id"] = df_p["uri"].apply(extrair_id_da_uri)

    df_t = df_t.dropna(subset=["idProposicao"])
    df_p = df_p.dropna(subset=["id"])

    # Filtro de tema único: exatamente 1 tema DISTINTO por proposição
    # (nunique, não value_counts, para tolerar linhas duplicadas do mesmo tema)
    n_temas = df_t.groupby("idProposicao")["tema"].nunique()
    ids_tema_unico = n_temas[n_temas == 1].index
    df_t_unico = (
        df_t[df_t["idProposicao"].isin(ids_tema_unico)]
        .drop_duplicates(subset="idProposicao")[["idProposicao", "codTema", "tema"]]
    )

    colunas_prop = ["id", "siglaTipo", "numero", "ano", "ementa", "ementaDetalhada",
                    "ultimoStatus_descricaoTramitacao"]
    colunas_prop = [c for c in colunas_prop if c in df_p.columns]

    return pd.merge(df_t_unico, df_p[colunas_prop], left_on="idProposicao", right_on="id")


def construir_dataset(args):
    log = []

    def registrar(msg=""):
        print(msg)
        log.append(str(msg))

    os.makedirs(DIR_DADOS_BRUTOS, exist_ok=True)
    os.makedirs(DIR_DATA, exist_ok=True)

    fontes = []
    etapas = []

    def etapa(df, manter, nome, descricao, exemplos=None):
        """Aplica um filtro booleano e registra a contagem antes/depois."""
        antes = len(df)
        df = df[manter]
        registro = {"etapa": nome, "descricao": descricao,
                    "linhas_antes": antes, "linhas_depois": len(df),
                    "removidas": antes - len(df)}
        if exemplos:
            registro["exemplos_removidos"] = exemplos
        etapas.append(registro)
        registrar(f"[{nome}] {antes} -> {len(df)} (-{antes - len(df)}): {descricao}")
        return df

    # ------------------------------------------------------------------ ingestão
    frames = []
    contagem_por_ano = {}
    for ano in range(args.ano_inicio, args.ano_fim + 1):
        df_ano = carregar_ano(ano, fontes)
        if df_ano is None:
            registrar(f"Ano {ano}: PULADO (falha no download).")
            continue
        frames.append(df_ano)
        contagem_por_ano[str(ano)] = len(df_ano)
        registrar(f"Ano {ano}: {len(df_ano)} proposições de tema único.")

    if not frames:
        registrar("Nenhum dado consolidado.")
        return

    df = pd.concat(frames, ignore_index=True)
    etapas.append({"etapa": "ingestao", "descricao": "merge tema-único por ano, concatenado",
                   "linhas_antes": None, "linhas_depois": len(df), "removidas": None})
    registrar(f"\nTotal ingerido: {len(df)} linhas.\n")

    # ------------------------------------------------------- saneamento textual
    # Normalização leve de espaços no texto armazenado (quebras de linha e
    # espaços múltiplos vindos da fonte não carregam informação).
    for col in ("ementa", "ementaDetalhada"):
        df[col] = df[col].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()

    df = etapa(df, df["ementa"] != "", "ementa_vazia", "remove linhas sem ementa")

    # Ordena por id ANTES de qualquer dedup: torna o 'keep=first' determinístico
    # independentemente da ordem de leitura dos arquivos.
    df = df.sort_values("id", kind="stable").reset_index(drop=True)
    df = etapa(df, ~df["id"].duplicated(keep="first"), "id_duplicado",
               "remove ids repetidos entre arquivos anuais")

    # ------------------------------------------------------- outliers de texto
    df["_norm"] = df["ementa"].map(normalizar_texto)
    tam = df["_norm"].str.len()
    tokens = df["_norm"].str.split().str.len()
    tem_letras = df["_norm"].str.contains(r"[a-z]", regex=True)

    lixo = (tam < args.min_chars) | (tokens < 3) | (~tem_letras)
    exemplos_lixo = df.loc[lixo, "ementa"].drop_duplicates().head(15).tolist()
    df = etapa(df, ~lixo, "ementa_lixo",
               f"ementas curtas demais (<{args.min_chars} chars ou <3 palavras) "
               "ou sem conteúdo alfabético (placeholders tipo 'p')",
               exemplos=exemplos_lixo)

    tam = df["_norm"].str.len()
    gigantes = tam > args.max_chars
    exemplos_gig = [e[:120] + "..." for e in df.loc[gigantes, "ementa"].head(5)]
    df = etapa(df, ~gigantes, "ementa_gigante",
               f"ementas com mais de {args.max_chars} caracteres (percentil ~99,9: "
               "listas em lote de dezenas de atos, rótulo único não confiável)",
               exemplos=exemplos_gig)

    # ------------------------------------------- boilerplate de outorga (rádio/TV)
    if not args.manter_outorgas:
        outorga = df["_norm"].str.contains(RE_SERVICO) & df["_norm"].str.contains(RE_ACAO)
        dist_tipo = df.loc[outorga, "siglaTipo"].value_counts().head(8).to_dict()
        df = etapa(df, ~outorga, "boilerplate_outorga",
                   "atos administrativos de outorga/renovação de concessão de "
                   "radiodifusão (texto de template; inflavam Comunicações a ~6,9x "
                   f"a mediana das classes). Distribuição por tipo: {dist_tipo}")

    # ------------------------------------------------- deduplicação por texto
    n_temas_por_texto = df.groupby("_norm")["tema"].transform("nunique")
    conflito = n_temas_por_texto > 1
    exemplos_conf = df.loc[conflito, "ementa"].drop_duplicates().head(8).map(
        lambda e: e[:120]).tolist()
    df = etapa(df, ~conflito, "texto_conflitante",
               "mesmo texto de ementa com temas DIFERENTES em proposições "
               "distintas: rótulo irreconciliável, todas as ocorrências removidas",
               exemplos=exemplos_conf)

    df = etapa(df, ~df["_norm"].duplicated(keep="first"), "texto_duplicado",
               "texto idêntico (normalizado) com o mesmo tema: mantém 1 ocorrência "
               "(evita vazamento treino/teste e contagem dupla)")

    # ------------------------------------------------- curadoria de temas
    excluido = df["tema"].isin(TEMAS_EXCLUIDOS)
    dist_excluidos = df.loc[excluido, "tema"].value_counts().to_dict()
    df = etapa(df, ~excluido, "temas_excluidos",
               f"temas removidos por curadoria semântica (ver provenance.json): "
               f"{dist_excluidos}")

    # ------------------------------------------------- metadados saneados
    df["ano"] = df["ano"].astype("Int64")
    n_ano_zero = int((df["ano"] == 0).sum())
    df.loc[df["ano"] == 0, "ano"] = pd.NA
    registrar(f"[ano_invalido] {n_ano_zero} linhas com ano==0 (substitutivos SBT) "
              "marcadas como ano ausente (não removidas).")

    # ------------------------------------------------- saída
    df_final = pd.DataFrame({
        "id": df["id"].astype("int64"),
        "tema": df["tema"],
        "ementa": df["ementa"],
        "ementa_detalhada": df["ementaDetalhada"].replace("", pd.NA),
        "cod_tema": df["codTema"].astype("int64"),
        "sigla_tipo": df["siglaTipo"],
        "ano": df["ano"],
        "transformada_em_lei": df["ultimoStatus_descricaoTramitacao"]
            .str.contains(TERMO_LEI, na=False),
    }).sort_values("id", kind="stable").reset_index(drop=True)

    df_final.to_csv(ARQUIVO_DATASET, index=False, encoding="utf-8")

    distribuicao = df_final["tema"].value_counts()
    registrar(f"\nDataset final: {len(df_final)} proposições, {distribuicao.size} temas.")
    registrar(f"Razão maior/menor classe: {distribuicao.iloc[0] / distribuicao.iloc[-1]:.1f}x "
              f"({distribuicao.index[0]} {distribuicao.iloc[0]} / "
              f"{distribuicao.index[-1]} {distribuicao.iloc[-1]})")
    registrar(f"Transformadas em lei: {int(df_final['transformada_em_lei'].sum())}.")
    registrar("\nDistribuição final por tema:")
    registrar(distribuicao.to_string())
    registrar(f"\nExportado para {ARQUIVO_DATASET}.")

    # ------------------------------------------------- proveniência
    proveniencia = {
        "gerado_em": datetime.datetime.now().isoformat(timespec="seconds"),
        "script": "pipeline/build_dataset.py",
        "parametros": {
            "ano_inicio": args.ano_inicio,
            "ano_fim": args.ano_fim,
            "min_chars": args.min_chars,
            "max_chars": args.max_chars,
            "manter_outorgas": bool(args.manter_outorgas),
        },
        "ambiente": info_ambiente(),
        "fontes": fontes,
        "linhas_ingeridas_por_ano": contagem_por_ano,
        "etapas_curadoria": etapas,
        "temas_excluidos_justificativa": TEMAS_EXCLUIDOS,
        "ano_zero_marcado_ausente": n_ano_zero,
        "distribuicao_final": distribuicao.to_dict(),
        "saida": {
            "arquivo": os.path.basename(ARQUIVO_DATASET),
            "linhas": len(df_final),
            "temas": int(distribuicao.size),
            "sha256": sha256_arquivo(ARQUIVO_DATASET),
        },
    }
    salvar_json(proveniencia, ARQUIVO_PROVENIENCIA)
    registrar(f"Proveniência salva em {ARQUIVO_PROVENIENCIA}.")

    with open(ARQUIVO_RELATORIO, "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print(f"Relatório de curadoria salvo em {ARQUIVO_RELATORIO}.")


if __name__ == "__main__":
    configurar_stdout()
    parser = argparse.ArgumentParser(
        description="Constrói o dataset curado {id, tema, ementa} da Câmara (v4).")
    parser.add_argument("--ano-inicio", type=int, default=2001)
    parser.add_argument("--ano-fim", type=int, default=2026)
    parser.add_argument("--min-chars", type=int, default=20,
                        help="Descarta ementas com menos caracteres que isso (padrão 20).")
    parser.add_argument("--max-chars", type=int, default=2000,
                        help="Descarta ementas com mais caracteres que isso (padrão 2000, ~p99,9).")
    parser.add_argument("--manter-outorgas", action="store_true",
                        help="NÃO remove o boilerplate de outorga de radiodifusão.")
    args = parser.parse_args()
    construir_dataset(args)
