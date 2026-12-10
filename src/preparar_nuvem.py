
from pathlib import Path
from io import BytesIO
import subprocess
import sys
import zipfile

import requests

RAIZ = Path(__file__).resolve().parents[1]
ORIGEM = RAIZ / "data" / "ml-latest-small"
PROCESSADOS = RAIZ / "data" / "processed"

URL = (
    "https://files.grouplens.org/datasets/"
    "movielens/ml-latest-small.zip"
)


def executar(nome):
    subprocess.run(
        [sys.executable, str(RAIZ / "src" / nome)],
        cwd=RAIZ,
        check=True
    )


def garantir_dados():

    filmes = PROCESSADOS / "filmes.parquet"
    avaliacoes = (
        PROCESSADOS / "avaliacoes_historicas.parquet"
    )
    treino = PROCESSADOS / "treino.parquet"

    if all(
        arquivo.exists()
        for arquivo in [filmes, avaliacoes, treino]
    ):
        return

    ORIGEM.mkdir(parents=True, exist_ok=True)
    PROCESSADOS.mkdir(parents=True, exist_ok=True)

    arquivos = [
        "movies.csv",
        "ratings.csv",
        "links.csv",
        "tags.csv"
    ]

    faltantes = [
        nome for nome in arquivos
        if not (ORIGEM / nome).exists()
    ]

    if faltantes:
        print("Baixando MovieLens...")

        resposta = requests.get(URL, timeout=90)
        resposta.raise_for_status()

        with zipfile.ZipFile(
            BytesIO(resposta.content)
        ) as compactado:

            for nome in faltantes:
                conteudo = compactado.read(
                    f"ml-latest-small/{nome}"
                )
                (ORIGEM / nome).write_bytes(conteudo)

    if not filmes.exists() or not avaliacoes.exists():
        print("Preparando os dados...")
        executar("preparar_base.py")

    if not treino.exists():
        print("Gerando treino e validacao...")
        executar("dividir_dados.py")

    if not filmes.exists() or not treino.exists():
        raise RuntimeError(
            "Falha ao gerar arquivos Parquet."
        )

    print("Dados preparados com sucesso!")


if __name__ == "__main__":
    garantir_dados()
