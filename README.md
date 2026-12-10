
# 🎬 CineMatch AI

Sistema híbrido de recomendação de filmes desenvolvido em Python como projeto acadêmico de pós-graduação em Ciência de Dados na UTFPR.

## Sobre o projeto

O CineMatch AI recomenda filmes com base nas avaliações informadas pelos usuários, combinando similaridade de gêneros e popularidade histórica.

## Tecnologias

- Python
- Pandas e NumPy
- Scikit-learn
- Streamlit
- Apache Parquet com Snappy
- API TMDB

## Modelos avaliados

- A: Similaridade de gêneros
- B: Gêneros e qualidade histórica
- C: Popularidade
- D: Modelo híbrido

## Resultados

Na validação com 594 usuários, o modelo híbrido com 70% de popularidade e 30% de similaridade obteve:

- Precision@10: 6,84%
- Recall@10: 7,24%
- HitRate@10: 38,05%

Os resultados são experimentais e apresentam limitações metodológicas descritas no artigo.

## Dados

Fonte: MovieLens Latest Small

https://grouplens.org/datasets/movielens/

Os dados originais não são redistribuídos neste repositório.

Para reproduzir os experimentos, baixe o MovieLens Latest Small e extraia seus arquivos em:

data/ml-latest-small/

Execute os scripts de preparação, divisão dos dados e avaliação disponíveis em src/.

## Aplicação

Após preparar os dados, execute:

```powershell
python -m streamlit run app.py
```

Os arquivos Parquet devem estar na pasta data/processed/.

A integração com o TMDB utiliza um token de leitura configurado localmente em .streamlit/secrets.toml.

## Autor

Keniel Henrique Oliveira Campagnollo

Projeto acadêmico — UTFPR, 2026.