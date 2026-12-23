"""Etapa 5 — Escore de Prioridade e Consolidação de Concordância entre Métodos.

Referência: Aggarwal & Sathe (2017) — Outlier Ensembles.
Postura epistemológica:
    O escore serve exclusivamente para priorizar registros que merecem análise
    contextual, classificáveis qualitativamente em:
    (a) explicado por regra/contexto;
    (b) atipicidade sem explicação encontrada;
    (c) inconclusivo.
"""

from __future__ import annotations

import pandas as pd

CATEGORIAS_ANALISE_CONTEXTUAL = (
    "explicado por regra/contexto",
    "atipicidade sem explicação encontrada",
    "inconclusivo",
)


def calcular_escore_concordancia(df_sinais: pd.DataFrame, colunas_flag: list[str]) -> pd.DataFrame:
    """Consolida quantidade e proporção de métodos que sinalizaram cada registro."""
    out = df_sinais.copy()
    flags = out[colunas_flag].fillna(False).astype(int)
    out["qtd_metodos_sinalizados"] = flags.sum(axis=1)
    out["escore_concordancia"] = out["qtd_metodos_sinalizados"] / max(len(colunas_flag), 1)
    return out
