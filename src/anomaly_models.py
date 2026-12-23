"""Etapa 2 — Aprendizado Não Supervisionado (Isolation Forest e Local Outlier Factor).

Referências: Liu, Ting & Zhou (2008), Breunig et al. (2000), Schiavon (2019), Nunes et al. (2021).
Regras:
- Operar sobre pagamentos positivos (valor_pago > 0) com transformação log10.
- Isolation Forest: contamination=0.01, random_state=42.
- LOF: executado por órgão, n_neighbors=20, variáveis padronizadas, sinalização para LOF > 1.5.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from src.config import ISO_CONTAMINATION, LOF_N_NEIGHBORS, LOF_THRESHOLD, RANDOM_STATE
from src.ingestion import criar_chave_credor


def construir_atributos_quantitativos(df_positivos: pd.DataFrame) -> pd.DataFrame:
    """Gera atributos quantitativos de valor (log10), frequência e concentração por credor/órgão."""
    df = df_positivos.copy()
    df["credor_chave"] = criar_chave_credor(df)
    df["log10_valor_pago"] = np.log10(df["valor_pago"])

    # Frequência de empenhos do credor no órgão e total pago do credor no órgão
    freq_orgao_credor = df.groupby(["orgao", "credor_chave"])["valor_pago"].transform("count")
    soma_orgao_credor = df.groupby(["orgao", "credor_chave"])["valor_pago"].transform("sum")
    soma_orgao = df.groupby("orgao")["valor_pago"].transform("sum")

    df["freq_credor_orgao"] = freq_orgao_credor
    df["log10_freq_credor_orgao"] = np.log10(freq_orgao_credor.clip(lower=1))
    df["razao_concentracao_orgao"] = soma_orgao_credor / soma_orgao.replace(0, np.nan)

    return df


def executar_isolation_forest(
    df_features: pd.DataFrame,
    colunas_modelo: list[str] | None = None,
    contamination: float = ISO_CONTAMINATION,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Executa Isolation Forest e retorna escore contínuo e flag de sinalização."""
    cols = colunas_modelo or [
        "log10_valor_pago",
        "log10_freq_credor_orgao",
        "razao_concentracao_orgao",
    ]
    X = df_features[cols].fillna(0.0).to_numpy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    modelo = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    pred = modelo.fit_predict(X_scaled)
    score = -modelo.decision_function(X_scaled)  # maior = mais atípico

    out = pd.DataFrame(index=df_features.index)
    out["iso_score"] = score
    out["iso_sinalizado"] = pred == -1
    return out


def executar_lof_por_orgao(
    df_features: pd.DataFrame,
    colunas_modelo: list[str] | None = None,
    n_neighbors: int = LOF_N_NEIGHBORS,
    lof_threshold: float = LOF_THRESHOLD,
) -> pd.DataFrame:
    """Executa Local Outlier Factor separadamente por órgão sobre variáveis padronizadas."""
    cols = colunas_modelo or [
        "log10_valor_pago",
        "log10_freq_credor_orgao",
        "razao_concentracao_orgao",
    ]

    lof_scores = pd.Series(np.nan, index=df_features.index, dtype=float)

    for _, grupo in df_features.groupby("orgao"):
        if len(grupo) <= n_neighbors:
            continue
        X = grupo[cols].fillna(0.0).to_numpy()
        X_scaled = StandardScaler().fit_transform(X)

        lof = LocalOutlierFactor(n_neighbors=n_neighbors, n_jobs=-1)
        lof.fit(X_scaled)
        # negative_outlier_factor_ é negativo; valor positivo típico ~1.0, >1.5 indica atipicidade local
        lof_scores.loc[grupo.index] = -lof.negative_outlier_factor_

    out = pd.DataFrame(index=df_features.index)
    out["lof_score"] = lof_scores
    out["lof_sinalizado"] = lof_scores > lof_threshold
    return out
