
from pathlib import Path
import argparse
import os
import time
import tomllib

import pandas as pd
import requests


# ==========================================
# 1. CONFIGURACOES
# ==========================================

RAIZ = Path(__file__).resolve().parents[1]
PASTA = RAIZ / "data" / "processed"

ARQUIVO_ORIGINAL = PASTA / "filmes.parquet"
ARQUIVO_CACHE = PASTA / "traducoes_tmdb.parquet"
ARQUIVO_FINAL = PASTA / "filmes_ptbr.parquet"
ARQUIVO_TOKEN = RAIZ / ".streamlit" / "secrets.toml"

COLUNAS_CACHE = [
    "movieId",
    "titulo_ptbr",
    "titulo_original_tmdb",
    "sinopse_ptbr",
    "poster_path",
    "status",
    "consultado_em",
]


# ==========================================
# 2. CARREGAR CREDENCIAIS
# ==========================================

with open(ARQUIVO_TOKEN, "rb") as arquivo:
    token = tomllib.load(arquivo)["TMDB_TOKEN"]

sessao = requests.Session()

sessao.headers.update({
    "Authorization": f"Bearer {token}",
    "accept": "application/json",
})


# ==========================================
# 3. FUNCOES AUXILIARES
# ==========================================

def salvar_parquet(dados, destino):
    """Salva primeiro em arquivo temporario."""
    temporario = destino.with_name(
        destino.stem + ".tmp.parquet"
    )

    dados.to_parquet(
        temporario,
        index=False,
        compression="snappy"
    )

    os.replace(temporario, destino)


def carregar_cache():
    if ARQUIVO_CACHE.exists():
        cache = pd.read_parquet(ARQUIVO_CACHE)

        # Evita manter dados localizados antigos
        datas = pd.to_datetime(
            cache["consultado_em"],
            errors="coerce",
            utc=True
        )

        limite = (
            pd.Timestamp.now(tz="UTC")
            - pd.Timedelta(days=170)
        )

        cache = cache.loc[datas >= limite].copy()
    else:
        cache = pd.DataFrame(columns=COLUNAS_CACHE)

    return cache


def incorporar_cache(cache, novos):
    """Grava as consultas e limpa o buffer."""
    if not novos:
        return cache

    novos_df = pd.DataFrame(novos)

    cache = pd.concat(
        [cache, novos_df],
        ignore_index=True
    )

    cache = cache.drop_duplicates(
        subset=["movieId"],
        keep="last"
    )

    cache["movieId"] = cache["movieId"].astype("int64")

    salvar_parquet(cache, ARQUIVO_CACHE)

    novos.clear()
    return cache


def consultar_tmdb(tmdb_id):
    """Busca os metadados localizados com tentativas."""
    url = (
        f"https://api.themoviedb.org/3/movie/"
        f"{tmdb_id}"
    )

    for tentativa in range(4):
        try:
            resposta = sessao.get(
                url,
                params={"language": "pt-BR"},
                timeout=15
            )
        except requests.RequestException as erro:
            if tentativa < 3:
                time.sleep(2 ** tentativa)
                continue

            print(f"Erro de conexao: {erro}")
            return None

        if resposta.status_code == 200:
            dados = resposta.json()

            return {
                "titulo_ptbr": dados.get("title"),
                "titulo_original_tmdb": dados.get(
                    "original_title"
                ),
                "sinopse_ptbr": dados.get("overview"),
                "poster_path": dados.get("poster_path"),
                "status": "ok",
            }

        if resposta.status_code == 404:
            return {
                "titulo_ptbr": None,
                "titulo_original_tmdb": None,
                "sinopse_ptbr": None,
                "poster_path": None,
                "status": "nao_encontrado",
            }

        if resposta.status_code in (401, 403):
            raise RuntimeError(
                "Falha de autenticacao ou permissao no TMDB."
            )

        if resposta.status_code in (
            429, 500, 502, 503, 504
        ):
            espera = resposta.headers.get(
                "Retry-After", ""
            )

            segundos = (
                int(espera)
                if espera.isdigit()
                else 2 ** (tentativa + 1)
            )

            print(
                f"HTTP {resposta.status_code}. "
                f"Nova tentativa em {segundos}s."
            )

            time.sleep(segundos)
            continue

        print(
            f"Erro HTTP {resposta.status_code} "
            f"no TMDB ID {tmdb_id}"
        )
        return None

    return None


def gerar_catalogo(filmes, cache):
    """Une o MovieLens com os dados do TMDB."""
    colunas_extras = [
        coluna for coluna in COLUNAS_CACHE
        if coluna != "movieId"
    ]

    catalogo = filmes.merge(
        cache[["movieId"] + colunas_extras],
        on="movieId",
        how="left",
        validate="one_to_one"
    )

    # Se nao houver titulo localizado, usar MovieLens
    catalogo["titulo_ptbr"] = (
        catalogo["titulo_ptbr"]
        .replace("", pd.NA)
        .fillna(catalogo["title"])
    )

    # Criar titulo de exibicao com ano
    def formatar_titulo(linha):
        titulo = str(linha["titulo_ptbr"])

        if pd.notna(linha["ano"]):
            ano = int(linha["ano"])

            if not titulo.endswith(f"({ano})"):
                titulo = f"{titulo} ({ano})"

        return titulo

    catalogo["titulo_exibicao"] = catalogo.apply(
        formatar_titulo,
        axis=1
    )

    salvar_parquet(catalogo, ARQUIVO_FINAL)

    print("\n=== CATALOGO GERADO ===")
    print("Total de filmes:", len(catalogo))
    print(
        "Consultas TMDB concluidas:",
        (catalogo["status"] == "ok").sum()
    )
    print("Arquivo:", ARQUIVO_FINAL)


# ==========================================
# 4. EXECUCAO PRINCIPAL
# ==========================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limite",
        type=int,
        default=20,
        help="Quantidade de filmes novos (0 = todos)"
    )

    parser.add_argument(
        "--movie-id",
        type=int,
        default=None,
        help="Consultar um movieId especifico"
    )

    args = parser.parse_args()

    filmes = pd.read_parquet(ARQUIVO_ORIGINAL)
    cache = carregar_cache()

    if args.movie_id is not None:
        candidatos = filmes.loc[
            filmes["movieId"] == args.movie_id
        ]

        if candidatos.empty:
            raise ValueError(
                "movieId inexistente no catalogo."
            )
    else:
        candidatos = filmes

    # Ignorar os filmes ja consultados
    concluidos = set(cache["movieId"])

    pendentes = candidatos.loc[
        ~candidatos["movieId"].isin(concluidos)
    ]

    if args.movie_id is None and args.limite > 0:
        pendentes = pendentes.head(args.limite)

    print("\n=== ATUALIZACAO DO CATALOGO ===")
    print("Total no MovieLens:", len(filmes))
    print("Ja armazenados no cache:", len(cache))
    print("Pendentes nesta execucao:", len(pendentes))

    novos = []

    try:
        for numero, (_, filme) in enumerate(
            pendentes.iterrows(),
            start=1
        ):
            movie_id = int(filme["movieId"])
            tmdb_id = filme["tmdbId"]

            if pd.isna(tmdb_id) or int(tmdb_id) <= 0:
                dados = {
                    "titulo_ptbr": None,
                    "titulo_original_tmdb": None,
                    "sinopse_ptbr": None,
                    "poster_path": None,
                    "status": "sem_tmdb",
                }
            else:
                dados = consultar_tmdb(int(tmdb_id))

                # Nao registrar falhas temporarias
                if dados is None:
                    print(
                        "Consulta interrompida. "
                        "Execute novamente para continuar."
                    )
                    break

                # Pequena pausa para respeitar a API
                time.sleep(0.3)

            dados["movieId"] = movie_id
            dados["consultado_em"] = (
                pd.Timestamp.now(tz="UTC").isoformat()
            )

            novos.append(dados)

            print(
                f"[{numero}/{len(pendentes)}] "
                f"{filme['title']} - {dados['status']}"
            )

            # Salvar a cada 20 registros
            if len(novos) >= 20:
                cache = incorporar_cache(cache, novos)

    except KeyboardInterrupt:
        print("\nInterrompido pelo usuario.")

    finally:
        # Preservar o trabalho ainda nao salvo
        cache = incorporar_cache(cache, novos)

        # Gerar catalogo completo, mesmo parcial
        gerar_catalogo(filmes, cache)

        sessao.close()


if __name__ == "__main__":
    main()
