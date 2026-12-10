
from pathlib import Path
import pandas as pd

# ========================================
# 1. CONFIGURAÇÃO DAS PASTAS
# ========================================

RAIZ = Path(__file__).resolve().parents[1]

ORIGEM = RAIZ / "data" / "ml-latest-small"
DESTINO = RAIZ / "data" / "processed"

# Cria a pasta processed caso não exista
DESTINO.mkdir(parents=True, exist_ok=True)


# ========================================
# 2. LEITURA DOS DADOS
# ========================================

print("Carregando os arquivos CSV...")

filmes = pd.read_csv(ORIGEM / "movies.csv")
links = pd.read_csv(ORIGEM / "links.csv")
avaliacoes = pd.read_csv(ORIGEM / "ratings.csv")
tags = pd.read_csv(ORIGEM / "tags.csv")

print(f"Filmes encontrados: {len(filmes):,}")
print(f"Avaliações encontradas: {len(avaliacoes):,}")
print(f"Tags encontradas: {len(tags):,}")


# ========================================
# 3. TRATAMENTO DOS FILMES
# ========================================

# Extrai o ano do final do título
filmes["ano"] = pd.to_numeric(
    filmes["title"].str.extract(r"\((\d{4})\)$")[0],
    errors="coerce"
).astype("Int64")

# Adiciona os identificadores externos
filmes = filmes.merge(
    links[["movieId", "tmdbId"]],
    on="movieId",
    how="left",
    validate="one_to_one"
)

filmes["tmdbId"] = filmes["tmdbId"].astype("Int64")


# ========================================
# 4. AVALIAÇÕES HISTÓRICAS ATÉ 2015
# ========================================

# Associa cada avaliação ao ano do filme
avaliacoes_com_ano = avaliacoes.merge(
    filmes[["movieId", "ano"]],
    on="movieId",
    how="inner",
    validate="many_to_one"
)

# Seleciona avaliações de filmes lançados até 2015
avaliacoes_historicas = avaliacoes_com_ano.loc[
    avaliacoes_com_ano["ano"].le(2015).fillna(False)
].drop(columns="ano")


# ========================================
# 5. SALVAR EM PARQUET COM SNAPPY
# ========================================

filmes.to_parquet(
    DESTINO / "filmes.parquet",
    engine="pyarrow",
    compression="snappy",
    index=False
)

avaliacoes_historicas.to_parquet(
    DESTINO / "avaliacoes_historicas.parquet",
    engine="pyarrow",
    compression="snappy",
    index=False
)

tags.to_parquet(
    DESTINO / "tags.parquet",
    engine="pyarrow",
    compression="snappy",
    index=False
)

print("\nArquivos Parquet criados!")


# ========================================
# 6. VERIFICAÇÃO DOS FILMES ESCOLHIDOS
# ========================================

escolhidos = [
    "Interstellar (2014)",
    "Matrix, The (1999)",
    "Jurassic Park (1993)"
]

resultado = filmes.loc[
    filmes["title"].isin(escolhidos),
    ["movieId", "title", "ano", "genres", "tmdbId"]
]

print("\n=== FILMES ENCONTRADOS ===")
print(resultado.to_string(index=False))

print("\n=== RESUMO FINAL ===")
print(f"Total de filmes: {len(filmes):,}")
print(f"Avaliações históricas: {len(avaliacoes_historicas):,}")
print(f"Filmes sem ano identificado: {filmes['ano'].isna().sum()}")
print(f"Pasta de saída: {DESTINO}")
