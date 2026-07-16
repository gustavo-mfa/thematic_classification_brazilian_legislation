"""
Pipeline v2: retoma a abordagem original (v0_concept) priorizando o tema curado
da Câmara dos Deputados como rótulo de classificação.

A taxonomia de temas da Câmara é um vocabulário controlado (~31 classes, ex.:
Saúde, Educação, Comunicações), muito mais adequado como alvo de um classificador
do que a indexação livre do Senado usada na v1_lexml (>2000 termos multi-rótulo).

Fluxo:
 1. Ingestão em lote: baixa os CSVs anuais de proposições e de temas do portal
    de dados abertos da Câmara (cache em dados_camara/, download com streaming,
    validação de tamanho e retry com backoff exponencial).
 2. Saneamento: normaliza IDs a partir das URIs quando necessário.
 3. Filtro de tema único: mantém apenas proposições com exatamente 1 tema
    associado -- heurística deliberada de qualidade de rótulo, para que cada
    exemplo tenha um alvo não ambíguo.
 4. Merge com os metadados da proposição (ementa, ementa detalhada, tipo, ano,
    status de tramitação).
 5. Saída: dataset_temas_camara.csv com {id, tema, ementa, ementa_detalhada}
    mais colunas auxiliares. O texto integral é deliberadamente ignorado nesta
    versão: a ementa é o insumo do classificador.

Refinamentos sobre a v0:
 - Mantém TODAS as proposições de tema único (não apenas as homologadas em lei),
   multiplicando o volume de dados de treinamento; a coluna booleana
   `transformada_em_lei` preserva o recorte antigo para quem precisar dele.
 - Remove duplicatas e linhas sem ementa.
 - Saída em CSV UTF-8 (xlsx trunca células longas e é mais lento).
 - Guard de __main__ (os scripts da v0 executavam no import) e range de anos
   configurável por linha de comando.
"""
import argparse
import os
import time

import pandas as pd
import requests

# raiz do repo: este script vive em historico/baseline_sem_curadoria/
RAIZ_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIRETORIO_DADOS = os.path.join(RAIZ_REPO, "dados_camara")
ARQUIVO_SAIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset_temas_camara.csv")

URL_PROP = "http://dadosabertos.camara.leg.br/arquivos/proposicoes/csv/proposicoes-{ano}.csv"
URL_TEMA = "http://dadosabertos.camara.leg.br/arquivos/proposicoesTemas/csv/proposicoesTemas-{ano}.csv"

TERMO_LEI = "Transformado em Norma Jurídica"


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


def carregar_ano(ano):
    """Baixa (se necessário) e carrega os dois CSVs de um ano; retorna o merge de tema único."""
    file_prop = os.path.join(DIRETORIO_DADOS, f"proposicoes-{ano}.csv")
    file_tema = os.path.join(DIRETORIO_DADOS, f"proposicoesTemas-{ano}.csv")

    for url, path in [(URL_PROP.format(ano=ano), file_prop), (URL_TEMA.format(ano=ano), file_tema)]:
        if not os.path.exists(path):
            print(f"Baixando {url}...")
            if not baixar_arquivo(url, path):
                return None
            time.sleep(1)

    df_p = pd.read_csv(file_prop, sep=";", encoding="utf-8")
    df_t = pd.read_csv(file_tema, sep=";", encoding="utf-8")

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

    df_merged = pd.merge(df_t_unico, df_p[colunas_prop], left_on="idProposicao", right_on="id")
    return df_merged


def construir_dataset(ano_inicio, ano_fim):
    os.makedirs(DIRETORIO_DADOS, exist_ok=True)

    frames = []
    for ano in range(ano_inicio, ano_fim + 1):
        df_ano = carregar_ano(ano)
        if df_ano is None:
            print(f"Ano {ano}: pulado (falha no download).")
            continue
        frames.append(df_ano)
        print(f"Ano {ano}: {len(df_ano)} proposições de tema único.")

    if not frames:
        print("Nenhum dado consolidado.")
        return

    df = pd.concat(frames, ignore_index=True)

    # Saneamento final
    df = df.dropna(subset=["ementa"])
    df = df[df["ementa"].str.strip() != ""]
    # Proposições reapresentadas em anos diferentes podem repetir o id
    df = df.drop_duplicates(subset="id", keep="first")

    df_final = pd.DataFrame({
        "id": df["id"].astype(int),
        "tema": df["tema"],
        "ementa": df["ementa"],
        "ementa_detalhada": df["ementaDetalhada"],
        "cod_tema": df["codTema"],
        "sigla_tipo": df["siglaTipo"],
        "ano": df["ano"],
        "transformada_em_lei": df["ultimoStatus_descricaoTramitacao"]
            .str.contains(TERMO_LEI, na=False),
    })

    df_final.to_csv(ARQUIVO_SAIDA, index=False, encoding="utf-8")

    print(f"\nDataset final: {len(df_final)} proposições, {df_final['tema'].nunique()} temas.")
    print(f"Transformadas em lei: {df_final['transformada_em_lei'].sum()}.")
    print(f"Exportado para {ARQUIVO_SAIDA}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Constrói o dataset curado {id, tema, ementa} da Câmara.")
    parser.add_argument("--ano-inicio", type=int, default=2018)
    parser.add_argument("--ano-fim", type=int, default=2024)
    args = parser.parse_args()
    construir_dataset(args.ano_inicio, args.ano_fim)
