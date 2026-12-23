"""Etapa 1 — Triagem Estatística pela Lei de Newcomb-Benford (1º dígito significativo).

Referências: Cavalcanti (2014) e Pereira (2025).
Regras:
- Operar estritamente sobre valores positivos (valor_pago > 0).
- Teste Qui-Quadrado global e por órgão (n >= 100).
- Z-Score por dígito com limiar crítico |Z| > 2.57 (99% de confiança) e MAD.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.config import BENFORD_MIN_N_ORGAO, BENFORD_Z_CRITICO

DIGITOS = np.arange(1, 10)
PROB_BENFORD_D1 = np.log10(1.0 + 1.0 / DIGITOS)


def extrair_primeiro_digito(valores: pd.Series) -> pd.Series:
    """Extrai o 1º dígito significativo (1..9) de valores estritamente positivos."""
    positivos = valores[valores.notna() & (valores > 0)].astype(float)
    expoente = np.floor(np.log10(positivos))
    d1 = np.floor(positivos / (10.0 ** expoente)).astype(int)
    return d1.clip(1, 9)


def testar_benford_d1(
    valores: pd.Series,
    z_critico: float = BENFORD_Z_CRITICO,
) -> tuple[pd.DataFrame, dict]:
    """Executa teste de aderência à Lei de Benford (1º dígito) com Qui-Quadrado, Z-Score e MAD."""
    d1 = extrair_primeiro_digito(valores)
    n = len(d1)
    if n == 0:
        raise ValueError("Nenhum valor estritamente positivo disponível para teste de Benford.")

    contagens = d1.value_counts().reindex(DIGITOS, fill_value=0).to_numpy(dtype=float)
    prop_obs = contagens / n
    esperadas = PROB_BENFORD_D1 * n

    # Qui-Quadrado de aderência
    chi2_stat, p_valor = stats.chisquare(f_obs=contagens, f_exp=esperadas)

    # Z-Score por dígito (com correção de continuidade padrão quando aplicável)
    erro_padrao = np.sqrt((PROB_BENFORD_D1 * (1.0 - PROB_BENFORD_D1)) / n)
    diff_abs = np.abs(prop_obs - PROB_BENFORD_D1)
    correcao = 1.0 / (2.0 * n)
    z_scores = np.where(
        diff_abs > correcao,
        np.sign(prop_obs - PROB_BENFORD_D1) * (diff_abs - correcao) / erro_padrao,
        0.0,
    )

    # Mean Absolute Deviation (MAD)
    mad = float(np.mean(diff_abs))

    tabela = pd.DataFrame(
        {
            "digito": DIGITOS,
            "observado_n": contagens.astype(int),
            "esperado_n": esperadas,
            "prop_observada": prop_obs,
            "prop_esperada": PROB_BENFORD_D1,
            "desvio_pp": (prop_obs - PROB_BENFORD_D1) * 100.0,
            "z_score": z_scores,
            "sinalizado_z": np.abs(z_scores) > z_critico,
        }
    )

    resumo = {
        "n": int(n),
        "chi2": float(chi2_stat),
        "p_valor": float(p_valor),
        "mad": mad,
        "digitos_sinalizados": tabela.loc[tabela["sinalizado_z"], "digito"].tolist(),
    }
    return tabela, resumo


def testar_benford_por_orgao(
    df_positivos: pd.DataFrame,
    coluna_valor: str = "valor_pago",
    min_n: int = BENFORD_MIN_N_ORGAO,
    z_critico: float = BENFORD_Z_CRITICO,
) -> pd.DataFrame:
    """Aplica o teste de Benford (D1) por órgão para órgãos com n >= min_n."""
    resultados = []
    for orgao, grupo in df_positivos.groupby("orgao"):
        if len(grupo) < min_n:
            continue
        _, resumo = testar_benford_d1(grupo[coluna_valor], z_critico=z_critico)
        resultados.append(
            {
                "orgao": orgao,
                "n": resumo["n"],
                "chi2": resumo["chi2"],
                "p_valor": resumo["p_valor"],
                "mad": resumo["mad"],
                "qtd_digitos_sinalizados": len(resumo["digitos_sinalizados"]),
                "digitos_sinalizados": ",".join(map(str, resumo["digitos_sinalizados"])),
            }
        )

    return pd.DataFrame(resultados).sort_values("mad", ascending=False).reset_index(drop=True)
