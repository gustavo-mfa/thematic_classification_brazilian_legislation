"""
Empacota os artefatos pesados em zips prontos para virar assets de uma
Release do GitHub, calcula o SHA-256 de cada um e imprime:
 1. os comandos `gh release` para publicar;
 2. o bloco ARTEFATOS pronto para colar em baixar_modelos.py.

Uso:  python empacotar_release.py [--com-dados] [--tag v1.0]
Saída: zips em ../release_assets/ (pasta fora do controle de versão).
"""
import argparse
import hashlib
import os
import zipfile

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_SAIDA = os.path.join(RAIZ, "release_assets")

# nome do zip: lista de (caminho relativo à raiz, prefixo dentro do zip)
PACOTES = {
    "modelos_svm.zip": [
        ("pipeline/outputs/modelo_tema.joblib", ""),
        ("pipeline/outputs/modelo_tema_temporal.joblib", ""),
    ],
    "modelo_transformer.zip": [("pipeline/outputs/modelo_transformer", "modelo_transformer")],
    "modelo_transformer_temporal.zip": [
        ("pipeline/outputs/modelo_transformer_temporal", "modelo_transformer_temporal")],
}
PACOTES_DADOS = {
    "dataset_temas_v4.zip": [("pipeline/data/dataset_temas_v4.csv", "")],
    "dados_camara_snapshot.zip": [("dados_camara", "dados_camara")],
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


def zipar(nome, itens):
    saida = os.path.join(DIR_SAIDA, nome)
    with zipfile.ZipFile(saida, "w", zipfile.ZIP_DEFLATED) as z:
        for rel, prefixo in itens:
            origem = os.path.join(RAIZ, rel)
            if os.path.isfile(origem):
                z.write(origem, os.path.join(prefixo, os.path.basename(origem)))
            else:
                for pasta, _dirs, arquivos in os.walk(origem):
                    # checkpoints de treino não vão para a release
                    if "checkpoints" in pasta:
                        continue
                    for arq in arquivos:
                        caminho = os.path.join(pasta, arq)
                        arcname = os.path.join(prefixo, os.path.relpath(caminho, origem))
                        z.write(caminho, arcname)
    tamanho = os.path.getsize(saida) / 1e6
    sha = sha256_arquivo(saida)
    print(f"  {nome}: {tamanho:.0f} MB, sha256 {sha[:16]}...")
    return sha


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Empacota assets para a Release.")
    parser.add_argument("--com-dados", action="store_true")
    parser.add_argument("--tag", default="v1.0")
    args = parser.parse_args()

    os.makedirs(DIR_SAIDA, exist_ok=True)
    pacotes = dict(PACOTES)
    if args.com_dados:
        pacotes.update(PACOTES_DADOS)

    print(f"Empacotando em {DIR_SAIDA}:")
    hashes = {nome: zipar(nome, itens) for nome, itens in pacotes.items()}

    print("\n--- publicar (requer `gh auth login` e o repo no GitHub) ---")
    print(f'gh release create {args.tag} --title "Modelos e dados {args.tag}" '
          f'--notes "Artefatos treinados; SHA-256 no README."')
    nomes = " ".join(f'"{os.path.join(DIR_SAIDA, n)}"' for n in pacotes)
    print(f"gh release upload {args.tag} {nomes}")

    print("\n--- colar em ferramentas/baixar_modelos.py ---")
    for nome, sha in hashes.items():
        destino = ("pipeline/outputs" if "modelo" in nome
                   else "pipeline/data" if "dataset" in nome else ".")
        print(f'    "{nome}": ("{sha}", "{destino}"),')
