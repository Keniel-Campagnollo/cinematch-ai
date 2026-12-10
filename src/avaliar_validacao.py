
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

# ==========================================
# 1. CARREGAR DADOS
# ==========================================

RAIZ = Path(__file__).resolve().parents[1]
PASTA = RAIZ / "data" / "processed"

filmes = pd.read_parquet(PASTA / "filmes.parquet")
treino = pd.read_parquet(PASTA / "treino.parquet")
validacao = pd.read_parquet(PASTA / "validacao.parquet")

# Utilizamos filmes lançados até 2015
filmes = filmes.loc[
    filmes["ano"].le(2015).fillna(False)
].reset_index(drop=True)

# ==========================================
# 2. TRANSFORMAR GENEROS EM VETORES
# ==========================================

matriz = filmes["genres"].str.get_dummies(sep="|")

matriz = matriz.drop(
    columns=["(no genres listed)"],
    errors="ignore"
)

X = matriz.to_numpy(dtype=np.float32)
X_normalizado = normalize(X)

movie_ids = filmes["movieId"].to_numpy()

indice = {
    movie_id: pos
    for pos, movie_id in enumerate(movie_ids)
}

# ==========================================
# 3. ESTATISTICAS HISTORICAS DO TREINO
# ==========================================

estatisticas = treino.groupby("movieId")["rating"].agg(
    media="mean",
    quantidade="count"
)

media_global = treino["rating"].mean()

medias = (
    filmes["movieId"]
    .map(estatisticas["media"])
    .fillna(media_global)
    .to_numpy()
)

quantidades = (
    filmes["movieId"]
    .map(estatisticas["quantidade"])
    .fillna(0)
    .to_numpy()
)

# Média ajustada
m = 20

nota_ajustada = (
    quantidades / (quantidades + m) * medias
    + m / (quantidades + m) * media_global
)

qualidade = (nota_ajustada - 0.5) / 4.5

# Popularidade normalizada
popularidade = np.log1p(quantidades)
maximo = popularidade.max()

popularidade_norm = (
    popularidade / maximo
    if maximo > 0
    else np.zeros_like(popularidade)
)

# ==========================================
# 4. FUNCAO PARA RECOMENDAR
# ==========================================

def recomendar(pontuacoes, vistos, k=10):
    valores = pontuacoes.copy()

    for movie_id in vistos:
        pos = indice.get(movie_id)

        if pos is not None:
            valores[pos] = -np.inf

    posicoes = np.argsort(
        -valores,
        kind="stable"
    )[:k]

    return set(movie_ids[posicoes])


# ==========================================
# 5. AVALIAR OS USUARIOS
# ==========================================

resultados = []

validacao_por_usuario = {
    usuario: grupo
    for usuario, grupo in validacao.groupby("userId")
}

for usuario, notas_treino in treino.groupby("userId"):

    notas_validacao = validacao_por_usuario.get(usuario)

    if notas_validacao is None:
        continue

    relevantes = set(
        notas_validacao.loc[
            notas_validacao["rating"] >= 4,
            "movieId"
        ]
    )

    # Só avaliar usuários com filmes relevantes
    if not relevantes:
        continue

    vistos = notas_treino["movieId"].tolist()

    posicoes = [
        indice[movie_id]
        for movie_id in vistos
        if movie_id in indice
    ]

    if len(posicoes) < 5:
        continue

    pesos = (
        notas_treino.loc[
            notas_treino["movieId"].isin(indice),
            "rating"
        ].to_numpy() - 3
    )

    perfil = (
        X[posicoes] * pesos[:, None]
    ).sum(axis=0)

    norma = np.linalg.norm(perfil)

    if norma == 0:
        continue

    perfil /= norma

    similaridade = X_normalizado @ perfil

    # Modelo A: gêneros
    modelo_a = similaridade

    # Modelo B: gêneros + qualidade
    modelo_b = (
        0.85 * similaridade
        + 0.15 * qualidade
    )

    # Modelo C: popularidade
    modelo_c = popularidade_norm

    modelos = {
        "A - Generos": modelo_a,
        "B - Generos + qualidade": modelo_b,
        "C - Popularidade": modelo_c
    }

    # Testar pesos de personalização do Modelo D
    similaridade_norm = (similaridade + 1) / 2

    for peso_similaridade in [0.15, 0.30, 0.50, 0.70]:
        modelo_d = (
            (1 - peso_similaridade) * popularidade_norm
            + peso_similaridade * similaridade_norm
        )

        nome = f"D - Similaridade {peso_similaridade:.2f}"
        modelos[nome] = modelo_d

    # Calcular as métricas de cada modelo
    for nome, pontuacoes in modelos.items():

        top10 = recomendar(pontuacoes, vistos)

        acertos = len(top10 & relevantes)

        resultados.append({
            "usuario": usuario,
            "modelo": nome,
            "precision_10": acertos / 10,
            "recall_10": acertos / len(relevantes),
            "hit_rate_10": int(acertos > 0)
        })

# ==========================================
# 6. RESUMO DAS METRICAS
# ==========================================

df = pd.DataFrame(resultados)

if df.empty:
    raise ValueError(
        "Nenhum usuario elegivel para avaliacao."
    )

resumo = df.groupby("modelo").agg(
    usuarios=("usuario", "nunique"),
    precision_10=("precision_10", "mean"),
    recall_10=("recall_10", "mean"),
    hit_rate_10=("hit_rate_10", "mean")
)

resumo = resumo.sort_values(
    "hit_rate_10",
    ascending=False
)

print("\n=== RESULTADOS NA VALIDACAO ===")
print(resumo.round(4).to_string())

# ==========================================
# 7. EXPORTAR RESULTADOS
# ==========================================

DESTINO = RAIZ / "resultados"
DESTINO.mkdir(parents=True, exist_ok=True)

resumo.to_csv(
    DESTINO / "metricas_validacao.csv",
    encoding="utf-8-sig"
)

df.to_csv(
    DESTINO / "resultados_validacao_por_usuario.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nResultados de validacao exportados!")
