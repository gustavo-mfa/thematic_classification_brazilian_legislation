import pandas as pd
import requests
import os
import time

URL_PROP = "http://dadosabertos.camara.leg.br/arquivos/proposicoes/csv/proposicoes-{ano}.csv"
URL_TEMA = "http://dadosabertos.camara.leg.br/arquivos/proposicoesTemas/csv/proposicoesTemas-{ano}.csv"

def extrair_id_da_uri(uri):
    """Extrai o ID numérico do final da URI (ex: .../proposicoes/12345 -> 12345)"""
    try:
        return int(str(uri).split('/')[-1])
    except:
        return None

def baixar_arquivo(url, path, max_tentativas=5, timeout=60):
    """
    Baixa um arquivo via streaming (evita carregar tudo na memória de uma vez),
    valida o tamanho contra o Content-Length e tenta novamente em caso de falha
    de conexão (ex: IncompleteRead / ChunkedEncodingError).
    """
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
                    raise IOError(
                        f"Download incompleto: recebidos {baixado} de {total_esperado} bytes"
                    )

            os.replace(tmp_path, path)
            return True

        except (requests.exceptions.RequestException, IOError) as e:
            print(f"  -> Tentativa {tentativa}/{max_tentativas} falhou ({e}).")
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            if tentativa < max_tentativas:
                espera = 2 ** tentativa  # backoff exponencial: 2, 4, 8, 16, 32s
                print(f"     Aguardando {espera}s antes de tentar novamente...")
                time.sleep(espera)

    print(f"  -> Falha definitiva ao baixar {url} após {max_tentativas} tentativas.")
    return False


def baixar_e_processar_base(ano_inicio=2001, ano_fim=2024):
    diretorio = 'dados_camara'
    if not os.path.exists(diretorio):
        os.makedirs(diretorio)

    lista_proposicoes_tema_unico = []

    for ano in range(ano_inicio, ano_fim + 1):
        file_prop = f"{diretorio}/proposicoes-{ano}.csv"
        file_tema = f"{diretorio}/proposicoesTemas-{ano}.csv"

        # 1. Download (com streaming, validação de tamanho e retry automático)
        for url, path in [(URL_PROP.format(ano=ano), file_prop), (URL_TEMA.format(ano=ano), file_tema)]:
            if not os.path.exists(path):
                print(f"Baixando {url}...")
                baixar_arquivo(url, path)
                time.sleep(1)

        try:
            # 2. Leitura e Normalização de Colunas
            df_p = pd.read_csv(file_prop, sep=';', encoding='utf-8')
            df_t = pd.read_csv(file_tema, sep=';', encoding='utf-8')

            # Normalizar ID no arquivo de temas
            if 'idProposicao' not in df_t.columns and 'uriProposicao' in df_t.columns:
                df_t['idProposicao'] = df_t['uriProposicao'].apply(extrair_id_da_uri)
            
            # Normalizar ID no arquivo de proposições
            if 'id' not in df_p.columns and 'uri' in df_p.columns:
                df_p['id'] = df_p['uri'].apply(extrair_id_da_uri)

            # Remover linhas onde o ID não pôde ser extraído
            df_t = df_t.dropna(subset=['idProposicao'])
            df_p = df_p.dropna(subset=['id'])

            # 3. Filtrar proposições com exatamente 1 tema
            contagem_temas = df_t['idProposicao'].value_counts()
            ids_tema_unico = contagem_temas[contagem_temas == 1].index
            df_t_filtrado = df_t[df_t['idProposicao'].isin(ids_tema_unico)]
            
            # 4. Merge
            df_merged = pd.merge(
                df_t_filtrado[['idProposicao', 'tema']], 
                df_p[['id', 'ementa', 'ementaDetalhada', 'siglaTipo', 'numero', 'ano', 'ultimoStatus_descricaoTramitacao']], 
                left_on='idProposicao', right_on='id'
            )

            lista_proposicoes_tema_unico.append(df_merged)
            print(f"Ano {ano}: {len(df_merged)} registros processados.")

        except Exception as e:
            print(f"Erro ao processar ano {ano}: {e}")

    # 5. Saídas em XLSX
    if lista_proposicoes_tema_unico:
        full_df = pd.concat(lista_proposicoes_tema_unico, ignore_index=True)
        
        # Saída 1: Todas com tema único
        full_df.to_excel("todas_proposicoes_tema_unico.xlsx", index=False)
        
        # Saída 2: Apenas homologadas (Transformado em Norma Jurídica) [3]
        termo_lei = "Transformado em Norma Jurídica"
        df_homologadas = full_df[full_df['ultimoStatus_descricaoTramitacao'].str.contains(termo_lei, na=False)]
        df_homologadas.to_excel("proposicoes_homologadas_tema_unico.xlsx", index=False)
        
        print("\nArquivos Excel gerados com sucesso.")
    else:
        print("Nenhum dado consolidado.")

# Execução (ajuste o ano_fim para o ano atual conforme necessário)
baixar_e_processar_base(2001, 2026)

# import pandas as pd
# import requests
# import time

# # Configurações de acesso
# BASE_URL = "https://dadosabertos.camara.leg.br/api/v2"
# HEADERS = {'Accept': 'application/json'}

# def processar_base_leis_tema_unico(caminho_csv):
#     """
#     Lê o CSV de proposições, filtra as que se tornaram lei,
#     extrai temas via API e mantém apenas aquelas com 1 único tema.
#     """
#     print(f"Lendo arquivo: {caminho_csv}...")
#     # 1. Ler o CSV de proposições (padrão do Portal de Dados Abertos) [1]
#     df = pd.read_csv(caminho_csv, sep=';', encoding='utf-8')
    
#     # 2. Filtrar ciclo de vida: Apenas proposições aprovadas e transformadas em lei [5]
#     # No CSV da Câmara, isso é geralmente identificado pela descrição do status 
#     # ou pela presença de um link para a norma jurídica gerada.
#     termo_lei = "Transformado em Norma Jurídica"
#     df_leis = df[df['ultimoStatus_descricaoTramitacao'].str.contains(termo_lei, na=False)].copy()
    
#     print(f"Encontradas {len(df_leis)} proposições transformadas em lei. Verificando temas...")

#     resultados_finais = []

#     # 3. Iterar pelas leis para extrair temas e aplicar o filtro de 'tema único'
#     for index, row in df_leis.iterrows():
#         prop_id = row['id']
        
#         try:
#             # Consulta endpoint /proposicoes/{id}/temas [3, 5]
#             response = requests.get(f"{BASE_URL}/proposicoes/{prop_id}/temas", headers=HEADERS)
            
#             if response.status_code == 200:
#                 temas_dados = response.json().get('dados', [])
                
#                 # 4. Filtrar: Exatamente 1 e somente 1 tema relacionado [2]
#                 if len(temas_dados) == 1:
#                     print(temas_dados[0])
#                     tema_unico = temas_dados[0].get('tema', 'Sem tema')
#                     print(tema_unico)
#                     # 5. Estruturar informações para o CSV final
#                     # Possibilidade de expansão fácil incluindo mais chaves de 'row'
#                     resultados_finais.append({
#                         'id': prop_id,
#                         'ementa': row['ementa'],
#                         'ementa_detalhada': row.get('ementaDetalhada', ''), # Pode ser nulo
#                         'tema_relacionado': tema_unico,
#                         'sigla_tipo': row['siglaTipo'],
#                         'numero': row['numero'],
#                         'ano': row['ano']
#                     })
#                     print(f"ID {prop_id} adicionado (Tema: {tema_unico})")
            
#             # Rate limiting preventivo [6, 7]
#             time.sleep(0.05)
            
#         except Exception as e:
#             print(f"Erro ao processar ID {prop_id}: {e}")

#     # 6. Gerar CSV final
#     df_final = pd.DataFrame(resultados_finais)
#     df_final.to_csv("proposicoes_leis_tema_unico.csv", index=False, encoding='utf-8')
#     print(f"\nProcesso concluído! {len(df_final)} registros salvos em 'proposicoes_leis_tema_unico.csv'.")

# # Exemplo de uso (substitua pelo nome do seu arquivo local)
# processar_base_leis_tema_unico("proposicoes-2025.csv")

# # import requests
# # import pandas as pd
# # import time

# # # Configurações de acesso à API v2 da Câmara
# # BASE_URL = "https://dadosabertos.camara.leg.br/api/v2"
# # HEADERS = {'Accept': 'application/json'}

# # def gerar_dataset_ia_completo(ano, max_itens=100):
# #     """
# #     Realiza o processo completo: busca proposições e associa seus temas 
# #     automaticamente sem necessidade de IDs manuais.
# #     """
# #     dataset = []
    
# #     # 1. Definir parâmetros de busca (limitado a 100 por requisição conforme a norma)
# #     # Fonte [4, 6]
# #     params = {
# #         'ano': ano,
# #         'itens': 100, 
# #         'ordem': 'ASC',
# #         'ordenarPor': 'id'
# #     }
    
# #     print(f"Iniciando coleta de proposições do ano {ano}...")
# #     response = requests.get(f"{BASE_URL}/proposicoes", params=params, headers=HEADERS)
    
# #     if response.status_code == 200:
# #         proposicoes = response.json()['dados']
        
# #         for i, prop in enumerate(proposicoes):
# #             if i >= max_itens: break
            
# #             prop_id = prop['id']
# #             ementa = prop['ementa']
            
# #             # 2. Buscar temas associados dinamicamente para o ID coletado
# #             # Fonte [3, 5]
# #             temas_url = f"{BASE_URL}/proposicoes/{prop_id}/temas"
# #             temas_resp = requests.get(temas_url, headers=HEADERS)
            
# #             if temas_resp.status_code == 200:
# #                 temas_dados = temas_resp.json()['dados']
# #                 # Extrai apenas os nomes das áreas temáticas (Saúde, Educação, etc.)
# #                 labels = [t['tema'] for t in temas_dados]
                
# #                 # 3. Consolidar no dataset (Texto para a IA + Rótulos/Labels)
# #                 dataset.append({
# #                     'id_proposicao': prop_id,
# #                     'ementa': ementa,
# #                     'categorias': "|".join(labels) # Formato ideal para treinamento
# #                 })
                
# #                 print(f"[{i+1}] Processado ID {prop_id}: {len(labels)} temas vinculados.")
            
# #             # Respeitar o limite de requisições por segundo para evitar erro 429
# #             time.sleep(0.1) 
            
# #     return pd.DataFrame(dataset)

# # # Execução do processo para gerar o "Padrão-Ouro" de treinamento
# # # Você pode definir o limite de itens para não sobrecarregar sua memória
# # df_ia = gerar_dataset_ia_completo(ano=2024, max_itens=10)

# # # Salvar o resultado para uso no modelo de IA
# # df_ia.to_csv("dataset_leis_classificadas.csv", index=False, encoding='utf-8')
# # print("\nProcesso concluído. Base de dados salva em 'dataset_leis_classificadas.csv'.")