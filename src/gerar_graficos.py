
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS = RAIZ / "resultados"

# Ler resultados da validacao
df = pd.read_csv(
    RESULTADOS / "metricas_validacao.csv",
    index_col=0
)

# Ordenar pelo HitRate
df = df.sort_values("hit_rate_10")

# Criar grafico
fig, ax = plt.subplots(figsize=(11, 6))

barras = ax.barh(
    df.index,
    df["hit_rate_10"] * 100
)

# Mostrar porcentagens nas barras
ax.bar_label(
    barras,
    fmt="%.2f%%",
    padding=4
)

ax.set_title(
    "HitRate@10 dos Modelos na Validação (594 usuários)"
)
ax.set_xlabel("HitRate@10 (%)")
ax.set_xlim(0, 45)

plt.tight_layout()

# Salvar imagem para o artigo
destino = RESULTADOS / "comparacao_modelos.png"
plt.savefig(destino, dpi=300)
plt.close()

print("Grafico salvo em:", destino)
print("\nResultados utilizados:")
print(df.round(4).to_string())
