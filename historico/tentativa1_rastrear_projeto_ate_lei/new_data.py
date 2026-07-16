import pandas as pd
import requests
import os
import time

# Configurações de URLs
URL_PROP = "http://dadosabertos.camara.leg.br/arquivos/proposicoes/csv/proposicoes-{ano}.csv"
URL_TEMA = "http://dadosabertos.camara.leg.br/arquivos/proposicoesTemas/csv/proposicoesTemas-{ano}.csv"
API_CAMARA = "https://dadosabertos.camara.leg.br/api/v2/proposicoes/{id}"
API_SENADO_LEI = "https://legis.senado.leg.br/dadosabertos/legislacao/{tipo}/{numero}/{ano}"

def extrair_id_da_uri(uri):
    try: return int(str(uri).split('/')[-1])
    except: return None

def obter_detalhes_e_texto(id_prop, sigla, numero, ano):
    """
    Busca o link do inteiro teor na Câmara e tenta encontrar 
    o texto estruturado/consolidado no Senado para leis homologadas.
    """
    link_texto_camara = ""
    link_texto_consolidado_senado = ""
    
    # 1. Busca link do inteiro teor original na Câmara [2, 6]
    try:
        res_c = requests.get(API_CAMARA.format(id=id_prop), headers={'Accept': 'application/json'})
        if res_c.status_code == 200:
            dados = res_c.json().get('dados', {})
            link_texto_camara = dados.get('urlInteiroTeor', '')
    except: pass

    # 2. Se for lei homologada, tenta o Senado para texto consolidado (XML/HTML) [1, 7]
    # Isso resolve o problema de proposições alteradoras [3]
    try:
        # Normaliza siglas para o padrão do Senado (ex: PL -> lei)
        tipo_norma = sigla.lower() 
        res_s = requests.get(API_SENADO_LEI.format(tipo=tipo_norma, numero=numero, ano=ano), 
                             headers={'Accept': 'application/json'})
        if res_s.status_code == 200:
            norma_dados = res_s.json().get('DetalheNorma', {}).get('Norma', {})
            # O Senado fornece links para textos compilados/consolidados
            link_texto_consolidado_senado = norma_dados.get('UrlTextoCompilado', '')
    except: pass

    return link_texto_camara, link_texto_consolidado_senado

def baixar_e_processar_completo(ano_inicio=2001, ano_fim=2024):
    diretorio = 'dados_camara'
    if not os.path.exists(diretorio): os.makedirs(diretorio)

    lista_total_tema_unico = []

    for ano in range(ano_inicio, ano_fim + 1):
        file_prop = f"{diretorio}/proposicoes-{ano}.csv"
        file_tema = f"{diretorio}/proposicoesTemas-{ano}.csv"

        # Download (Batch)
        for url, path in [(URL_PROP.format(ano=ano), file_prop), (URL_TEMA.format(ano=ano), file_tema)]:
            if not os.path.exists(path):
                print(f"Baixando {ano}...")
                res = requests.get(url)
                if res.status_code == 200:
                    with open(path, 'wb') as f: f.write(res.content)
                time.sleep(0.5)

        try:
            df_p = pd.read_csv(file_prop, sep=';', encoding='utf-8')
            df_t = pd.read_csv(file_tema, sep=';', encoding='utf-8')

            # Normalização de IDs [8]
            if 'idProposicao' not in df_t.columns: df_t['idProposicao'] = df_t['uriProposicao'].apply(extrair_id_da_uri)
            if 'id' not in df_p.columns: df_p['id'] = df_p['uri'].apply(extrair_id_da_uri)
            
            # Filtro Tema Único [9]
            contagem = df_t['idProposicao'].value_counts()
            ids_unicos = contagem[contagem == 1].index
            df_t_f = df_t[df_t['idProposicao'].isin(ids_unicos)]
            
            df_merged = pd.merge(df_t_f[['idProposicao', 'tema']], 
                                 df_p[['id', 'siglaTipo', 'numero', 'ano', 'ementa', 'ementaDetalhada', 'ultimoStatus_descricaoTramitacao']], 
                                 left_on='idProposicao', right_on='id')

            lista_total_tema_unico.append(df_merged)
            print(f"Ano {ano}: {len(df_merged)} registros filtrados.")
        except Exception as e: print(f"Erro no ano {ano}: {e}")

    if lista_total_tema_unico:
        full_df = pd.concat(lista_total_tema_unico, ignore_index=True)
        
        # Saída 1: Todas com Tema Único
        full_df.to_excel("todas_proposicoes_tema_unico.xlsx", index=False)

        # Saída 2: Apenas Homologadas com Enriquecimento de Texto Integral [3]
        termo_lei = "Transformado em Norma Jurídica"
        df_homol = full_df[full_df['ultimoStatus_descricaoTramitacao'].str.contains(termo_lei, na=False)].copy()
        
        print(f"Enriquecendo {len(df_homol)} leis homologadas com links de texto integral...")
        
        links_camara = []
        links_senado = []
        
        for idx, row in df_homol.iterrows():
            l_cam, l_sen = obter_detalhes_e_texto(row['id'], row['siglaTipo'], row['numero'], row['ano'])
            links_camara.append(l_cam)
            links_senado.append(l_sen)
            time.sleep(0.1) # Respeito ao rate limit [10]

        df_homol['link_inteiro_teor_original'] = links_camara
        df_homol['link_texto_consolidado_senado'] = links_senado
        
        df_homol.to_excel("proposicoes_homologadas_com_texto.xlsx", index=False)
        print("\nArquivos Excel gerados com sucesso.")

baixar_e_processar_completo(2001, 2026)