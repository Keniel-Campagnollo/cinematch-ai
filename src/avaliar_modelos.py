
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

# ==========================================
# 1. CARREGAR OS DADOS
# ==========================================

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "data" / "processed"

filmes = pd.read_parquet(DADOS / "filmes.parquet")
historico = pd.read_parquet(
    DADOS / "avaliacoes_historicas.parquet"
)

# Nosso estudo inicial usa filmes até 2015.
filmes = filmes.loc[
    filmes["ano"].le(2015).fillna(False)
].copy().reset_index(drop=True)

historico = historico.loc[
    historico["movieId"].isin(filmes["movieId"])
].copy()

# Organizar cronologicamente as avaliações
historico = historico.sort_values(
    ["userId", "timestamp", "movieId"]
)

# ==========================================
# 2. DIVIDIR TREINO E TESTE
# ==========================================

partes_treino = []
partes_teste = []

for usuario, grupo in historico.groupby("userId"):

    if len(grupo) < 10:
        continue

    qtd_teste = max(1, int(np.ceil(len(grupo) * 0.20)))

    partes_treino.append(grupo.iloc[:-qtd_teste])
    partes_teste.append(grupo.iloc[-qtd_teste:])

treino = pd.concat(partes_treino, ignore_index=True)
teste = pd.concat(partes_teste, ignore_index=True)

print("Avaliações de treino:", len(treino))
print("Avaliações de teste:", len(teste))

# ==========================================
# 3. PREPARAR AS CARACTERÍSTICAS
# ==========================================

matriz = filmes["genres"].str.get_dummies(sep="|")

matriz = matriz.drop(
    columns=["(no genres listed)"],
    errors="ignore"
)

X = matriz.to_numpy(dtype=np.float32)

# Vetores normalizados para similaridade cosseno
X_normalizado = normalize(X)

# Associar movieId à posição na matriz
indice_filme = {
    movie_id: indice
    for indice, movie_id in enumerate(filmes["movieId"])
}

# ==========================================
# 4. QUALIDADE HISTÓRICA: SÓ TREINO
# ==========================================

estatisticas = treino.groupby("movieId")["rating"].agg(
    nota_media="mean",
    quantidade="count"
)

filmes = filmes.join(estatisticas, on="movieId")

media_global = treino["rating"].mean()

filmes["nota_media"] = filmes["nota_media"].fillna(
    media_global
)

filmes["quantidade"] = filmes["quantidade"].fillna(0)

m = 20

v = filmes["quantidade"]
R = filmes["nota_media"]
C = media_global

nota_ajustada = (
    (v / (v + m)) * R
    + (m / (v + m)) * C
)

qualidade = ((nota_ajustada - 0.5) / 4.5).to_numpy()

# ==========================================
# MODELO C - POPULARIDADE
# ==========================================

# Utilizamos somente as quantidades do treino
pontuacao_popularidade = np.log1p(
    filmes["quantidade"].to_numpy()
)

# Normalizar a popularidade para o intervalo de 0 a 1
max_pop = pontuacao_popularidade.max()

popularidade_normalizada = (
    pontuacao_popularidade / max_pop
    if max_pop > 0
    else np.zeros_like(pontuacao_popularidade)
)

# ==========================================
# 5. FUNÇÃO PARA GERAR TOP 10
# ==========================================

def recomendar(pontuacoes, filmes_vistos, k=10):

    mascara = np.ones(len(filmes), dtype=bool)

    for movie_id in filmes_vistos:
        posicao = indice_filme.get(movie_id)

        if posicao is not None:
            mascara[posicao] = False

    pontuacoes_validas = np.where(
        mascara,
        pontuacoes,
        -np.inf
    )

    indices = np.argsort(
        -pontuacoes_validas,
        kind="stable"
    )[:k]

    return set(filmes.iloc[indices]["movieId"])


# ==========================================
# 6. AVALIAR USUÁRIOS
# ==========================================

resultados = []

teste_por_usuario = {
    usuario: grupo
    for usuario, grupo in teste.groupby("userId")
}

for usuario, avaliacoes_usuario in treino.groupby("userId"):

    avaliacoes_teste = teste_por_usuario.get(usuario)

    if avaliacoes_teste is None:
        continue

    # Considerar relevantes as notas >= 4 estrelas
    relevantes = set(
        avaliacoes_teste.loc[
            avaliacoes_teste["rating"] >= 4,
            "movieId"
        ]
    )

    if not relevantes:
        continue

    filmes_vistos = avaliacoes_usuario["movieId"].tolist()

    indices = [
        indice_filme[movie_id]
        for movie_id in filmes_vistos
    ]

    # Nota 3 representa preferência neutra
    pesos = (
        avaliacoes_usuario["rating"].to_numpy() - 3
    )

    perfil = (X[indices] * pesos[:, None]).sum(axis=0)

    norma = np.linalg.norm(perfil)

    if norma == 0:
        continue

    perfil = perfil / norma

    # Modelo A: apenas similaridade
    similaridade = X_normalizado @ perfil

    # Modelo B: similaridade + qualidade histórica
    pontuacao_b = (
        0.85 * similaridade + 0.15 * qualidade
    )

    # Normalizar a similaridade de -1 a 1 para 0 a 1
    similaridade_normalizada = (similaridade + 1) / 2

    # Modelo D: popularidade + personalização
    pontuacao_d = (
        0.70 * popularidade_normalizada
        + 0.30 * similaridade_normalizada
    )

    for nome, pontuacoes in [
        ("Modelo A", similaridade),
        ("Modelo B", pontuacao_b),
        ("Modelo C - Popularidade", pontuacao_popularidade),
        ("Modelo D - Hibrido", pontuacao_d)
    ]:
        top10 = recomendar(pontuacoes, filmes_vistos)

        acertos = len(top10 & relevantes)

        resultados.append({
            "modelo": nome,
            "usuario": usuario,
            "precision_10": acertos / 10,
            "recall_10": acertos / len(relevantes),
            "hit_rate_10": int(acertos > 0)
        })

# ==========================================
# 7. RESULTADOS EXPERIMENTAIS
# ==========================================

df_resultados = pd.DataFrame(resultados)

resumo = df_resultados.groupby("modelo").agg(
    usuarios=("usuario", "nunique"),
    precision_10=("precision_10", "mean"),
    recall_10=("recall_10", "mean"),
    hit_rate_10=("hit_rate_10", "mean")
)

print("\n=== RESULTADOS DOS MODELOS ===")
print(resumo.round(4).to_string())

# ==========================================
# EXPORTAR RESULTADOS EXPERIMENTAIS
# ==========================================

PASTA_RESULTADOS = RAIZ / "resultados"
PASTA_RESULTADOS.mkdir(exist_ok=True)

resumo.to_csv(
    PASTA_RESULTADOS / "metricas_modelos.csv",
    encoding="utf-8-sig"
)

df_resultados.to_csv(
    PASTA_RESULTADOS / "resultados_por_usuario.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nResultados exportados com sucesso!")