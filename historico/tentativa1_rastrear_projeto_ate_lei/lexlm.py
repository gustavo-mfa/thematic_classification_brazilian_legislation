import pandas as pd
import requests
import os
import time
import re
import xml.etree.ElementTree as ET

# ==========================================
# 1. Configurações de URLs e Endpoints
# ==========================================
URL_PROP = "http://dadosabertos.camara.leg.br/arquivos/proposicoes/csv/proposicoes-{ano}.csv"
URL_TEMA = "http://dadosabertos.camara.leg.br/arquivos/proposicoesTemas/csv/proposicoesTemas-{ano}.csv"

# APIs do Senado para mapeamento (Forward-Tracking)
API_SENADO_BUSCA = "https://legis.senado.leg.br/dadosabertos/materia/pesquisa/lista?sigla={sigla}&numero={numero}&ano={ano}"
API_SENADO_DETALHE = "https://legis.senado.leg.br/dadosabertos/materia/{codigo}"

# Resolvedor PURL do LexML Brasil
RESOLVEDOR_LEXML = "http://www.lexml.gov.br/urn/{urn}"

# ==========================================
# 2. Funções Auxiliares e Heurísticas
# ==========================================
def extrair_id_da_uri(uri):
    """Extrai o ID numérico da chave primária (URI) da Câmara."""
    try:
        return int(str(uri).strip('/').split('/')[-1])
    except:
        return None

def classificar_natureza_norma(ementa):
    """
    Fase 2: Triagem Heurística usando PLN básico (Expressões Regulares).
    Identifica se o texto originará uma lei "alteradora" ou "originária".
    """
    if not isinstance(ementa, str):
        return 'originaria'
    
    # Busca verbos retificadores típicos no início do texto
    padrao_alteracao = r'^(altera|acrescenta|modifica|dá nova redação|revoga)'
    
    if bool(re.search(padrao_alteracao, ementa.strip(), re.IGNORECASE)):
        return 'alteradora'
    return 'originaria'

# ==========================================
# 3. Interoperabilidade Institucional
# ==========================================
def buscar_dados_norma_gerada(sigla, numero, ano):
    """
    Fase 3: Salto Ontológico.
    Rastreia a proposição na API do Senado para encontrar a <NormaGerada> final.
    """
    url_busca = API_SENADO_BUSCA.format(sigla=sigla, numero=numero, ano=ano)
    
    try:
        # Busca o processo no Senado
        res_busca = requests.get(url_busca, headers={'Accept': 'application/xml'})
        if res_busca.status_code!= 200:
            return None
            
        root_busca = ET.fromstring(res_busca.content)
        materias = root_busca.findall('.//Materia')
        
        if materias:
            # Obtém o Código interno do Senado para a matéria
            codigo_materia = materias.find('Codigo').text
            url_detalhe = API_SENADO_DETALHE.format(codigo=codigo_materia)
            
            # Requisita os detalhes para interceptar a Norma Gerada (A Lei sancionada)
            res_det = requests.get(url_detalhe, headers={'Accept': 'application/xml'})
            if res_det.status_code == 200:
                root_det = ET.fromstring(res_det.content)
                norma_gerada = root_det.find('.//NormaGerada/IdentificacaoNorma')
                
                if norma_gerada is not None:
                    return {
                        'sigla_tipo': norma_gerada.find('SiglaTipoNorma').text, # Ex: LEI-n
                        'numero': norma_gerada.find('NumeroNorma').text,        # Ex: 10826
                        'ano': norma_gerada.find('AnoNorma').text,              # Ex: 2003
                        'data': norma_gerada.find('DataNorma').text             # Ex: 2003-12-22
                    }
    except Exception as e:
        print(f"Erro de interoperabilidade na matéria {sigla} {numero}/{ano}: {e}")
        
    return None

def baixar_texto_estruturado_lexml(dados_norma):
    """
    Fases 4 e 5: Enriquecimento via URN:LEX e Extração do XML/Texto Estruturado.
    """
    # Normalização dos tipos para a formação da URN (Ex: LEI-n -> lei)
    tipo_urn = dados_norma['sigla_tipo'].split('-').lower()
    if tipo_urn == 'lei':
        tipo_urn = 'lei'
    elif tipo_urn == 'lcp':
        tipo_urn = 'lei.complementar'
    
    # Construção rigorosa da URN de Referência
    urn_str = f"urn:lex:br:federal:{tipo_urn}:{dados_norma['data']};{dados_norma['numero']}"
    
    # Requisição ao Resolvedor
    url_lexml = RESOLVEDOR_LEXML.format(urn=urn_str)
    try:
        # Pede preferencialmente formatos estruturados como XML
        res_lexml = requests.get(url_lexml, headers={'Accept': 'application/xml'}, allow_redirects=True)
        if res_lexml.status_code == 200:
            return urn_str, res_lexml.text
    except Exception as e:
        print(f"Erro ao resolver URN {urn_str}: {e}")
        
    return urn_str, ""

# ==========================================
# 4. Pipeline Principal de Processamento
# ==========================================
def executar_pipeline_classificacao(ano_inicio, ano_fim):
    if not os.path.exists('dados_camara'):
        os.makedirs('dados_camara')

    lista_df_finais = []

    for ano in range(ano_inicio, ano_fim + 1):
        print(f"--- Processando Ano: {ano} ---")
        arq_p = f"dados_camara/proposicoes-{ano}.csv"
        arq_t = f"dados_camara/proposicoesTemas-{ano}.csv"

        # Fase 1: Ingestão de Lotes
        if not os.path.exists(arq_p):
            res_p = requests.get(URL_PROP.format(ano=ano))
            with open(arq_p, 'wb') as f: f.write(res_p.content)
            time.sleep(0.5)

        if not os.path.exists(arq_t):
            res_t = requests.get(URL_TEMA.format(ano=ano))
            with open(arq_t, 'wb') as f: f.write(res_t.content)
            time.sleep(0.5)

        df_p = pd.read_csv(arq_p, sep=';', encoding='utf-8')
        df_t = pd.read_csv(arq_t, sep=';', encoding='utf-8')

        # Normalização de IDs
        if 'idProposicao' not in df_t.columns and 'uriProposicao' in df_t.columns:
            df_t['idProposicao'] = df_t['uriProposicao'].apply(extrair_id_da_uri)
        if 'id' not in df_p.columns and 'uri' in df_p.columns:
            df_p['id'] = df_p['uri'].apply(extrair_id_da_uri)

        # Fase 1 cont.: Saneamento e Classificação Singular (Target Isolado)
        contagem = df_t['idProposicao'].value_counts()
        ids_tema_unico = contagem[contagem == 1].index
        df_t_filtrado = df_t[df_t['idProposicao'].isin(ids_tema_unico)]

        df_ano = pd.merge(df_p, df_t_filtrado[['idProposicao', 'tema']], 
                          left_on='id', right_on='idProposicao', how='inner')
        
        lista_df_finais.append(df_ano)

    full_df = pd.concat(lista_df_finais, ignore_index=True)
    
    # Filtra apenas propostas homologadas/convertidas em leis
    mascara_homologada = full_df['ultimoStatus_descricaoTramitacao'].str.contains('Transformado em Norma Jurídica', na=False)
    df_leis = full_df[mascara_homologada].copy()

    # Aplica a identificação lexica (Regex)
    df_leis['natureza_lei'] = df_leis['ementa'].apply(classificar_natureza_norma)
    
    # Preparação das colunas de enriquecimento final
    df_leis['urn_lex_gerada'] = ""
    df_leis['texto_integral_xml'] = ""

    print(f"Total de leis a serem processadas no Grafo e LexML: {len(df_leis)}")

    # Loop principal de enriquecimento interinstitucional
    for index, row in df_leis.iterrows():
        # Busca no Senado a lei gerada
        dados_norma = buscar_dados_norma_gerada(row, row['numero'], row['ano'])
        
        if dados_norma:
            # Transforma as chaves em URN e busca o conteúdo no padrão LexML
            urn, texto = baixar_texto_estruturado_lexml(dados_norma)
            df_leis.at[index, 'urn_lex_gerada'] = urn
            df_leis.at[index, 'texto_integral_xml'] = texto
            
            # Regra de Transplante no Grafo Jurídico
            if row['natureza_lei'] == 'alteradora':
                print(f" A norma {urn} é alteradora. Ação recomendada a seguir: " 
                      "Fazer parsing do XML para encontrar a tag <Remissao> (Lei Matriz) "
                      "e associar o texto da Lei Matriz ao tema original da proposição.")
        
        time.sleep(0.5)

    # Consolida a base de treinamento "Padrão-Ouro" purificada e enriquecida
    df_leis.to_excel('padrao_ouro_nlp_enriquecido.xlsx', index=False)
    print("Exportação concluída. Pronta para ingestão do modelo de PLN.")

if __name__ == "__main__":
    executar_pipeline_classificacao(2018, 2024)