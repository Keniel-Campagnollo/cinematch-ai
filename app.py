
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.preprocessing import normalize
from src.preparar_nuvem import garantir_dados

try:
    garantir_dados()
except Exception as erro:
    st.error("Erro ao preparar os dados.")
    st.exception(erro)
    st.stop()

# ==========================================
# 1. CONFIGURACAO DO SITE
# ==========================================

st.set_page_config(
    page_title="CineMatch AI",
    page_icon="🎬",
    layout="wide"
)

RAIZ = Path(__file__).resolve().parent
DADOS = RAIZ / "data" / "processed"

ARQUIVO_PTBR = DADOS / "filmes_ptbr.parquet"
ARQUIVO_ORIGINAL = DADOS / "filmes.parquet"

ARQUIVO_CATALOGO = (
    ARQUIVO_PTBR
    if ARQUIVO_PTBR.exists()
    else ARQUIVO_ORIGINAL
)


# ==========================================
# 2. TRADUCAO DOS GENEROS
# ==========================================

TRADUCOES_GENEROS = {
    "Action": "Ação",
    "Adventure": "Aventura",
    "Animation": "Animação",
    "Children": "Infantil",
    "Comedy": "Comédia",
    "Crime": "Crime",
    "Documentary": "Documentário",
    "Drama": "Drama",
    "Fantasy": "Fantasia",
    "Film-Noir": "Cinema noir",
    "Horror": "Terror",
    "IMAX": "IMAX",
    "Musical": "Musical",
    "Mystery": "Mistério",
    "Romance": "Romance",
    "Sci-Fi": "Ficção científica",
    "Thriller": "Suspense",
    "War": "Guerra",
    "Western": "Faroeste",
    "(no genres listed)": "Não informado"
}


def traduzir_generos(generos):
    if not isinstance(generos, str):
        return "Não informado"

    return ", ".join(
        TRADUCOES_GENEROS.get(genero, genero)
        for genero in generos.split("|")
    )


# ==========================================
# 3. CARREGAR CATALOGO E MODELO
# ==========================================

@st.cache_data
def carregar_dados(caminho_catalogo, versao_catalogo):

    filmes = pd.read_parquet(
        caminho_catalogo,
        engine="pyarrow"
    )

    treino = pd.read_parquet(
        DADOS / "treino.parquet",
        engine="pyarrow"
    )

    # Se ainda nao existir o catalogo traduzido
    if "titulo_exibicao" not in filmes.columns:
        filmes["titulo_exibicao"] = filmes["title"]

    filmes["titulo_exibicao"] = (
        filmes["titulo_exibicao"]
        .fillna(filmes["title"])
    )

    # Manter os generos originais para o modelo
    generos = (
        filmes["genres"]
        .fillna("(no genres listed)")
        .str.get_dummies(sep="|")
    )

    generos = generos.drop(
        columns=["(no genres listed)"],
        errors="ignore"
    )

    X = generos.to_numpy(dtype=np.float32)
    X_normalizado = normalize(X)

    # Popularidade a partir do treino historico
    contagens = treino.groupby("movieId").size()

    quantidade = (
        filmes["movieId"]
        .map(contagens)
        .fillna(0)
        .to_numpy(dtype=float)
    )

    popularidade = np.log1p(quantidade)

    if popularidade.max() > 0:
        popularidade /= popularidade.max()

    return filmes, X, X_normalizado, popularidade


# A versao do arquivo permite atualizar o cache
# quando o catalogo Parquet for modificado.
versao_catalogo = ARQUIVO_CATALOGO.stat().st_mtime_ns

filmes, X, X_normalizado, popularidade = carregar_dados(
    str(ARQUIVO_CATALOGO),
    versao_catalogo
)


# ==========================================
# 4. IDENTIFICADORES E NOMES
# ==========================================

nomes = dict(
    zip(
        filmes["movieId"],
        filmes["titulo_exibicao"]
    )
)

# Exibir o titulo localizado e o original
# para permitir a pesquisa pelos dois nomes.
nomes_busca = {}

for _, filme in filmes.iterrows():

    movie_id = int(filme["movieId"])
    titulo = str(filme["titulo_exibicao"])
    original = str(filme["title"])

    if titulo.casefold() != original.casefold():
        nomes_busca[movie_id] = (
            f"{titulo} | Original: {original}"
        )
    else:
        nomes_busca[movie_id] = titulo


indice = {
    int(movie_id): posicao
    for posicao, movie_id in enumerate(
        filmes["movieId"]
    )
}


# ==========================================
# 5. INTERFACE
# ==========================================

st.title("🎬 CineMatch AI")

st.write(
    "Descubra novos filmes com base nas suas "
    "preferências e nas avaliações históricas."
)

if "status" in filmes.columns:
    consultados = int(
        filmes["status"].eq("ok").sum()
    )

    st.caption(
        f"Catálogo: {len(filmes)} filmes | "
        f"Metadados consultados no TMDB: {consultados}"
    )


# ==========================================
# 6. SELECIONAR FILMES
# ==========================================

st.subheader("1. Selecione filmes que você já assistiu")

escolhidos = st.multiselect(
    "Pesquise pelo título brasileiro ou original:",
    options=filmes["movieId"].tolist(),
    format_func=lambda movie_id: nomes_busca[movie_id],
    default=[109487, 2571, 480]
)

st.caption(
    f"Filmes selecionados: {len(escolhidos)} | "
    "Mínimo necessário: 5"
)


# ==========================================
# 7. AVALIACOES DO USUARIO
# ==========================================

st.subheader("2. Avalie os filmes selecionados")

with st.form("formulario_avaliacoes"):

    notas = {}

    for movie_id in escolhidos:

        notas[movie_id] = st.slider(
            nomes[movie_id],
            min_value=0.5,
            max_value=5.0,
            value=3.0,
            step=0.5,
            key=f"nota_{movie_id}"
        )

    enviar = st.form_submit_button(
        "🎯 Gerar minhas recomendações",
        disabled=len(escolhidos) < 5
    )


# ==========================================
# 8. RECOMENDADOR
# ==========================================

if enviar:

    posicoes = [
        indice[movie_id]
        for movie_id in escolhidos
    ]

    # Nota 3 representa uma preferencia neutra
    pesos = np.array([
        notas[movie_id] - 3.0
        for movie_id in escolhidos
    ])

    # Perfil de generos do usuario
    perfil = (
        X[posicoes] * pesos[:, None]
    ).sum(axis=0)

    norma = np.linalg.norm(perfil)

    if norma == 0:

        st.info(
            "Suas notas geraram um perfil neutro. "
            "Vamos utilizar a popularidade "
            "como referência."
        )

        pontuacoes = popularidade.copy()

    else:

        perfil = perfil / norma

        similaridade = X_normalizado @ perfil

        similaridade_norm = (
            similaridade + 1
        ) / 2

        # Modelo D selecionado na validacao
        pontuacoes = (
            0.70 * popularidade
            + 0.30 * similaridade_norm
        )

    # Remover os filmes ja avaliados
    pontuacoes = pontuacoes.copy()

    for movie_id in escolhidos:
        pontuacoes[indice[movie_id]] = -np.inf

    melhores_indices = np.argsort(
        -pontuacoes,
        kind="stable"
    )[:10]


    # ======================================
    # 9. PREPARAR RECOMENDACOES
    # ======================================

    recomendacoes = filmes.iloc[
        melhores_indices
    ][
        ["titulo_exibicao", "ano", "genres"]
    ].copy()

    recomendacoes["generos_ptbr"] = (
        recomendacoes["genres"]
        .apply(traduzir_generos)
    )

    recomendacoes["pontuacao"] = (
        pontuacoes[melhores_indices].round(3)
    )


    # ======================================
    # 10. MOSTRAR RECOMENDACOES
    # ======================================

    st.subheader("3. Filmes recomendados para você")

    tabela = recomendacoes[
        [
            "titulo_exibicao",
            "ano",
            "generos_ptbr",
            "pontuacao"
        ]
    ].rename(columns={
        "titulo_exibicao": "Filme",
        "ano": "Ano",
        "generos_ptbr": "Gêneros",
        "pontuacao": "Pontuação"
    })

    st.dataframe(
        tabela,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "A pontuação é utilizada para ordenar "
        "as recomendações. Ela não representa "
        "uma probabilidade de gostar do filme."
    )
