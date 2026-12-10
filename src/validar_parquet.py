
from pathlib import Path
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
ORIGEM = RAIZ / "data" / "ml-latest-small"
DESTINO = RAIZ / "data" / "processed"

arquivos = [
    ("Filmes", "movies.csv", "filmes.parquet"),
    ("Avaliações", "ratings.csv", "avaliacoes_historicas.parquet"),
    ("Tags", "tags.csv", "tags.parquet")
]

print("=== COMPARAÇÃO DOS ARQUIVOS ===")

for nome, csv, parquet in arquivos:

    caminho_csv = ORIGEM / csv
    caminho_parquet = DESTINO / parquet

    tamanho_csv = caminho_csv.stat().st_size / 1024
    tamanho_parquet = caminho_parquet.stat().st_size / 1024

    print(f"\n{nome}")
    print(f"CSV: {tamanho_csv:.2f} KB")
    print(f"Parquet: {tamanho_parquet:.2f} KB")

    dados = pd.read_parquet(caminho_parquet, engine="pyarrow")

    print(f"Registros: {len(dados):,}")
    print(f"Colunas: {list(dados.columns)}")
    print(f"Linhas duplicadas exatas: {dados.duplicated().sum()}")
