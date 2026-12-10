
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. CARREGAR O CATÁLOGO
# ==========================================

RAIZ = Path(__file__).resolve().parents[1]

filmes = pd.read_parquet(
    RAIZ / "data" / "processed" / "filmes.parquet"
)

# ==========================================
# 2. SIMULAR AVALIAÇÕES DE UM USUÁRIO
# ==========================================

notas = {
    "Interstellar (2014)": 5.0,
    "Matrix, The (1999)": 4.5,
    "Jurassic Park (1993)": 4.0
}

# ==========================================
# 3. TRANSFORMAR GÊNEROS EM NÚMEROS
# ==========================================

matriz_generos = filmes["genres"].str.get_dummies(sep="|")

# Remove uma categoria que não representa gênero
matriz_generos = matriz_generos.drop(
    columns=["(no genres listed)"],
    errors="ignore"
)

# ==========================================
# 4. CONSTRUIR PERFIL DO USUÁRIO
# ==========================================

selecionados = filmes.loc[
    filmes["title"].isin(notas.keys())
]

if len(selecionados) != len(notas):
    raise ValueError("Um ou mais filmes não foram encontrados.")

# Nota 3 representa preferência neutra
pesos = selecionados["title"].map(notas) - 3.0

# Combina gêneros de acordo com as notas
perfil = matriz_generos.loc[selecionados.index].mul(
    pesos.to_numpy(), axis=0
).sum(axis=0).to_numpy()

if np.allclose(perfil, 0):
    raise ValueError("O perfil não possui preferências suficientes.")

# ==========================================
# 5. CALCULAR SIMILARIDADE
# ==========================================

similaridades = cosine_similarity(
    matriz_generos.to_numpy(),
    perfil.reshape(1, -1)
).ravel()

filmes["similaridade"] = similaridades


# ==========================================
# 5.1. ANALISAR AVALIAÇÕES HISTÓRICAS
# ==========================================

historico = pd.read_parquet(
    RAIZ / "data" / "processed" / "avaliacoes_historicas.parquet",
    engine="pyarrow"
)

# Média e quantidade de avaliações por filme
estatisticas = historico.groupby("movieId")["rating"].agg(
    nota_media="mean",
    quantidade="count"
).reset_index()

# Adicionar as estatísticas ao catálogo
filmes = filmes.merge(
    estatisticas,
    on="movieId",
    how="left",
    validate="one_to_one"
)

# Média geral das avaliações históricas
media_global = historico["rating"].mean()

# Filmes sem avaliação histórica
filmes["nota_media"] = filmes["nota_media"].fillna(
    media_global
)

filmes["quantidade"] = filmes["quantidade"].fillna(0)

# ==========================================
# 5.2. NOTA MÉDIA AJUSTADA
# ==========================================

# Quanto maior, mais avaliações são necessárias
# para que a média individual tenha grande peso.
m = 20

v = filmes["quantidade"]
R = filmes["nota_media"]
C = media_global

filmes["nota_ajustada"] = (
    (v / (v + m)) * R
    + (m / (v + m)) * C
)

# Transformar a nota ajustada em valor de 0 a 1
qualidade = (filmes["nota_ajustada"] - 0.5) / 4.5

# ==========================================
# 5.3. PONTUAÇÃO FINAL
# ==========================================

filmes["pontuacao_final"] = (
    filmes["similaridade"] * 0.85
    + qualidade * 0.15
)


# Remove os filmes já avaliados
recomendacoes = filmes.loc[
    ~filmes["title"].isin(notas.keys())
]

# Ordena pela similaridade
recomendacoes = recomendacoes.sort_values(
    "pontuacao_final",
    ascending=False
).head(10)

# ==========================================
# 6. MOSTRAR RESULTADOS
# ==========================================

print("\n=== FILMES AVALIADOS ===")

for titulo, nota in notas.items():
    print(f"{titulo}: {nota} estrelas")

print("\n=== TOP 10 RECOMENDAÇÕES ===")

print(
    recomendacoes[
        [
            "title",
            "similaridade",
            "nota_media",
            "quantidade",
            "pontuacao_final"
        ]
    ].round(3).to_string(index=False)
)

# ==========================================
# 8. COMPARAR OS DOIS MÉTODOS
# ==========================================

# Excluir os filmes já avaliados
candidatos = filmes.loc[
    ~filmes["title"].isin(notas.keys())
].copy()

# Modelo A: somente gêneros
modelo_a = candidatos.sort_values(
    "similaridade",
    ascending=False
).head(10)

# Modelo B: gêneros + qualidade histórica
modelo_b = candidatos.sort_values(
    "pontuacao_final",
    ascending=False
).head(10)

# Criar tabela comparativa
comparacao = pd.DataFrame({
    "Posicao": range(1, 11),
    "Modelo A": modelo_a["title"].to_list(),
    "Modelo B": modelo_b["title"].to_list()
})

print("\n=== COMPARACAO DOS MODELOS ===")
print(comparacao.to_string(index=False))
