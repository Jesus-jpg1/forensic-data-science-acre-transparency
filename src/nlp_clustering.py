"""Etapa 3 — Processamento de Linguagem Natural (TF-IDF + DBSCAN) no campo 'historico'.

Objetivo:
    Agrupar descrições textuais de despesas normativas/recorrentes (ex.: folhas,
    aposentadorias, diárias, auxílios tabelados, contratos contínuos) para
    contextualizar sinalizações numéricas e isolar registros textualmente atípicos
    (cluster == -1 no DBSCAN).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.cluster import DBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer

STOPWORDS_ADMIN_PT: list[str] = [
    "de", "da", "do", "das", "dos", "a", "o", "as", "os", "e", "em", "no", "na", "nos", "nas",
    "para", "por", "com", "sem", "ao", "aos", "um", "uma", "uns", "umas", "que", "se", "ou",
    "como", "pelo", "pela", "pelos", "pelas", "sobre", "entre", "ate", "apos", "conforme",
    "referente", "ref", "valor", "pagamento", "despesa", "empenho", "processo", "sei",
    "estado", "acre", "ac", "mes", "ano", "n", "nr",
]


def normalizar_texto_historico(serie: pd.Series) -> pd.Series:
    """Limpa e padroniza o campo textual 'historico' removendo números de processos/datas."""
    def _limpar(texto: str) -> str:
        s = str(texto).lower()
        s = re.sub(r"\d+", " ", s)
        s = re.sub(r"[^a-zà-ú\s]", " ", s)
        return re.sub(r"\s+", " ", s).strip()

    return serie.fillna("").astype(str).apply(_limpar)


def agrupar_historicos_dbscan(
    serie_historico: pd.Series,
    max_features: int = 3000,
    eps: float = 0.45,
    min_samples: int = 10,
    metric: str = "cosine",
) -> tuple[pd.Series, TfidfVectorizer, spmatrix]:
    """Vetoriza o campo 'historico' via TF-IDF e aplica DBSCAN (métrica cosseno).

    Nota: Rótulo -1 no DBSCAN indica descrições textuais isoladas (não agrupadas
    em padrões textuais densos/recorrentes).
    """
    textos = normalizar_texto_historico(serie_historico)
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        min_df=5,
        max_df=0.90,
        ngram_range=(1, 2),
        stop_words=STOPWORDS_ADMIN_PT,
    )
    matriz_tfidf = vectorizer.fit_transform(textos)

    clusterer = DBSCAN(eps=eps, min_samples=min_samples, metric=metric, n_jobs=-1)
    labels = clusterer.fit_predict(matriz_tfidf)

    return (
        pd.Series(labels, index=serie_historico.index, name="dbscan_cluster"),
        vectorizer,
        matriz_tfidf,
    )


def extrair_termos_por_cluster(
    matriz_tfidf: spmatrix,
    labels: pd.Series,
    vectorizer: TfidfVectorizer,
    top_n: int = 6,
) -> dict[int, str]:
    """Retorna os top_n termos/bigramas TF-IDF médios mais representativos de cada cluster."""
    feature_names = np.asarray(vectorizer.get_feature_names_out())
    labels_arr = labels.to_numpy()
    termos_cluster: dict[int, str] = {}

    for cid in sorted(set(labels_arr)):
        if cid == -1:
            termos_cluster[-1] = "[RUÍDO TEXTUAL — DESCRIÇÃO ISOLADA]"
            continue
        mask = labels_arr == cid
        media = np.asarray(matriz_tfidf[mask].mean(axis=0)).ravel()
        top_idx = media.argsort()[::-1][:top_n]
        termos_cluster[int(cid)] = ", ".join(feature_names[top_idx])

    return termos_cluster
