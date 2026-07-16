"""
Baixa os artefatos pesados (modelos e, opcionalmente, dados) da Release do
GitHub, confere o SHA-256 de cada zip e extrai nos caminhos exatos que os
scripts de pipeline/ esperam.

Uso:
    python baixar_modelos.py                # modelos (SVMs + 2x BERT)
    python baixar_modelos.py --com-dados    # + dataset e snapshot bruto

Os hashes abaixo vêm de MANIFEST (gerado por empacotar_release.py na hora de
publicar a Release); um download corrompido ou adulterado falha na conferência.
"""
import argparse
import hashlib
import os
import sys
import zipfile

import requests

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

URL_BASE = "https://github.com/gustavo-mfa/thematic_classification_brazilian_legislation/releases/download/v1.0"
ARTEFATOS = {
    # nome do zip: (sha256, diretório de extração relativo à raiz do repo)
    "modelos_svm.zip":                ("94e4e855fec25af49b207f48393c250183a42800601e91d6faaa495c8dc5a941", "pipeline/outputs"),
    "modelo_transformer.zip":         ("2fc29e2c414da0b6fc7681e204b9e3be9fcd893187213ddc1e8fd02c91ea968c", "pipeline/outputs"),
    "modelo_transformer_temporal.zip": ("81684d3c45e854cbfea927c66e8fdcf78fb7ab8162366620f20fa63dbc21d04d", "pipeline/outputs"),
}
ARTEFATOS_DADOS = {
    "dataset_temas_v4.zip":     ("6bb391ecc6d541b97cf40aace9b2bab98bddc8362afd5cbdc9bacf1041894908", "pipeline/data"),
    "dados_camara_snapshot.zip": ("a78619b244b522265ee6970e030f81c0f04b567bc9c7d8d10f9e75256afc241e", "."),
}


def sha256_arquivo(path, bloco=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            dados = f.read(bloco)
            if not dados:
                break
            h.update(dados)
    return h.hexdigest()


def baixar(nome, sha_esperado, destino_rel):
    url = f"{URL_BASE}/{nome}"
    zip_path = os.path.join(RAIZ, nome)
    if not os.path.exists(zip_path):
        print(f"Baixando {url} ...")
        with requests.get(url, stream=True, timeout=60) as res:
            res.raise_for_status()
            total = int(res.headers.get("content-length", 0))
            baixado = 0
            with open(zip_path + ".part", "wb") as f:
                for chunk in res.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)
                    baixado += len(chunk)
                    if total:
                        print(f"\r  {baixado / 1e6:.0f}/{total / 1e6:.0f} MB", end="")
            print()
        os.replace(zip_path + ".part", zip_path)

    sha = sha256_arquivo(zip_path)
    if sha_esperado != "<sha256>" and sha != sha_esperado:
        sys.exit(f"ERRO: SHA-256 de {nome} não confere!\n"
                 f"  esperado: {sha_esperado}\n  obtido:   {sha}\n"
                 "Apague o arquivo e baixe de novo.")
    print(f"  SHA-256 ok: {sha[:16]}...")

    destino = os.path.normpath(os.path.join(RAIZ, destino_rel))
    os.makedirs(destino, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(destino)
    print(f"  extraído em {destino}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Baixa modelos/dados da Release do GitHub.")
    parser.add_argument("--com-dados", action="store_true",
                        help="Baixa também o dataset curado e o snapshot bruto exato.")
    args = parser.parse_args()

    if "<usuario>" in URL_BASE:
        sys.exit("Configure URL_BASE e os SHA-256 no topo deste arquivo "
                 "(empacotar_release.py imprime o bloco pronto).")

    itens = dict(ARTEFATOS)
    if args.com_dados:
        itens.update(ARTEFATOS_DADOS)
    for nome, (sha, destino) in itens.items():
        baixar(nome, sha, destino)
    print("\nConcluído. Verifique com: python pipeline/predict_tema.py \"...\"")
