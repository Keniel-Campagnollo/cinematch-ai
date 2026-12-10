
from pathlib import Path
import pandas as pd

# ==========================================
# 1. CONFIGURAÇÃO
# ==========================================

RAIZ = Path(__file__).resolve().parents[1]
PASTA = RAIZ / "data" / "processed"

historico = pd.read_parquet(
    PASTA / "avaliacoes_historicas.parquet",
    engine="pyarrow"
)

# ==========================================
# 2. ORGANIZAR AVALIAÇÕES POR USUÁRIO E DATA
# ==========================================

historico = historico.sort_values(
    ["userId", "timestamp", "movieId"]
).reset_index(drop=True)

# Manter usuários com pelo menos 10 avaliações
quantidades = historico.groupby("userId")[
    "movieId"
].transform("size")

historico = historico.loc[
    quantidades >= 10
].copy().reset_index(drop=True)

# ==========================================
# 3. CRIAR OS LIMITES DA DIVISÃO
# ==========================================

grupo = historico.groupby("userId")

# Posição de cada avaliação dentro do usuário
posicao = grupo.cumcount()

# Total de avaliações daquele usuário
total = grupo["movieId"].transform("size")

limite_treino = (total * 0.60).astype(int)
limite_validacao = (total * 0.80).astype(int)

# ==========================================
# 4. DIVIDIR OS DADOS
# ==========================================

treino = historico.loc[
    posicao < limite_treino
].copy()

validacao = historico.loc[
    (posicao >= limite_treino)
    & (posicao < limite_validacao)
].copy()

teste = historico.loc[
    posicao >= limite_validacao
].copy()

# ==========================================
# 5. SALVAR EM PARQUET
# ==========================================

for nome, dados in [
    ("treino", treino),
    ("validacao", validacao),
    ("teste", teste)
]:
    dados.to_parquet(
        PASTA / f"{nome}.parquet",
        engine="pyarrow",
        compression="snappy",
        index=False
    )

    print(
        f"{nome}: {len(dados):,} avaliações | "
        f"{dados['userId'].nunique()} usuários"
    )

print("\nDivisão concluída!")
