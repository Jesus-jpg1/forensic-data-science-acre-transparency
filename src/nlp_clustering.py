"""Etapa 3 — Processamento de Linguagem Natural (TF-IDF + DBSCAN) no campo 'historico'.

Objetivo:
    Agrupar descrições textuais de despesas normativas/recorrentes (ex.: diárias,
    auxílios tabelados, contratos contínuos) para contextualizar sinalizações
    numéricas e isolar falsos positivos normativos.
"""

from __future__ import annotations

import re

import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import COLUNA_TEXTO


def normalizar_texto_historico(serie: pd.Series) -> pd.Series:
    """Limpa e padroniza o campo textual 'historico' para vetorização TF-IDF."""
    return (
        serie.fillna("")
        .astype(str)
        .str.lower()
        .apply(lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-zà-ú0-9\s]", " ", s)).strip())
    )


def agrupar_historicos_dbscan(
    serie_historico: pd.Series,
    max_features: int = 3000,
    eps: float = 0.5,
    min_samples: int = 10,
    metric: str = "cosine",
) -> tuple[pd.Series, TfidfVectorizer]:
    """Vetoriza o campo 'historico' via TF-IDF e aplica DBSCAN.

    Nota: Rótulo -1 no DBSCAN indica descrições textuais isoladas (não agrupadas
    em padrões textuais densos).
    """
    textos = normalizar_texto_historico(serie_historico)
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        min_df=5,
        max_df=0.95,
        ngram_range=(1, 2),
    )
    matriz_tfidf = vectorizer.fit_transform(textos)

    clusterer = DBSCAN(eps=eps, min_samples=min_samples, metric=metric, n_jobs=-1)
    labels = clusterer.fit_predict(matriz_tfidf)

    return pd.Series(labels, index=serie_historico.index, name="dbscan_cluster"), vectorizer
