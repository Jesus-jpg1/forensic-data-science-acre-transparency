"""Execução reprodutível da Etapa 6 (Complementar) — Fragmentação Temporal e Estudo de Caso Saúde / 4Health.

Gera tabelas em outputs/tables/ e figuras UFAC (300 dpi) em outputs/figures/.
Nota epistemológica: todas as saídas representam sinalizações de padrões de
fragmentação para análise contextual, jamais afirmação de fracionamento ilícito.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    COR_DESTAQUE_ALERTA,
    COR_UFAC_AMARELO,
    COR_UFAC_AZUL,
    OUTPUTS_FIGURES_DIR,
    OUTPUTS_TABLES_DIR,
)
from src.fragmentation import (
    TETOS_DISPENSA_POR_ANO,
    detectar_fragmentacao_mensal,
    detectar_potencial_fracionamento_teto,
    filtrar_universo_contratacoes_pj,
)
from src.ingestion import carregar_base_limpa, filtrar_pagamentos_positivos
from src.visualization import configurar_estilo_ufac


def fmt_int(n: int | float) -> str:
    return f"{int(round(n)):,}".replace(",", ".")


def fmt_reais_curto(v: float) -> str:
    if abs(v) >= 1e9:
        return f"R$ {v / 1e9:.2f} bi".replace(".", ",")
    if abs(v) >= 1e6:
        return f"R$ {v / 1e6:.2f} mi".replace(".", ",")
    return f"R$ {v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def plotar_panorama_fracionamento(
    df_teto: pd.DataFrame,
    df_mensal: pd.DataFrame,
    destino: Path,
) -> None:
    """Plota evolução anual dos casos sinalizados abaixo do teto e Top 10 órgãos em fragmentação mensal."""
    configurar_estilo_ufac()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.5), gridspec_kw={"width_ratios": [1.0, 1.35]})

    por_ano = df_teto.groupby("ano").agg(
        grupos_total=("soma_valor_ano", "count"),
        grupos_sem_licit=("pct_cita_licitacao", lambda s: int((s == 0).sum())),
    ).reindex([2020, 2021, 2022, 2023, 2024, 2025], fill_value=0)

    x = np.arange(len(por_ano))
    w = 0.38
    b1 = ax1.bar(x - w / 2, por_ano["grupos_total"], width=w, color=COR_UFAC_AZUL, label="Todos os grupos abaixo do teto")
    b2 = ax1.bar(
        x + w / 2,
        por_ano["grupos_sem_licit"],
        width=w,
        color=COR_DESTAQUE_ALERTA,
        label="Sem citação de licitação/contrato",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(por_ano.index.astype(str), fontweight="bold")
    ax1.set_ylim(0, max(por_ano["grupos_total"].max(), 1) * 1.22)
    ax1.set_xlabel("Ano", fontweight="bold")
    ax1.set_ylabel("Grupos (Órgão × Credor × Elemento)", fontweight="bold")
    ax1.set_title("Sinalizações de Potencial Fracionamento Abaixo do Teto", fontsize=11.0, fontweight="bold")
    ax1.legend(frameon=True, fontsize=8.5, loc="upper left")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + por_ano["grupos_total"].max() * 0.015, fmt_int(h), ha="center", fontsize=8.0, fontweight="bold")

    top_org = (
        df_mensal.groupby("orgao", as_index=False)
        .agg(qtd_meses_frag=("qtd_empenhos_mes", "count"), soma_valor=("soma_valor_mes", "sum"))
        .sort_values("qtd_meses_frag", ascending=False)
        .head(10)
        .iloc[::-1]
    )
    labels = [o[:38] + "..." if len(o) > 41 else o for o in top_org["orgao"]]
    bars = ax2.barh(labels, top_org["qtd_meses_frag"], color=COR_UFAC_AZUL, alpha=0.92)
    xmax = max(top_org["qtd_meses_frag"].max(), 1)
    ax2.set_xlim(0, xmax * 1.24)
    ax2.set_xlabel("Ocorrências de Alta Fragmentação Mensal (>= 5 empenhos/mês)", fontweight="bold")
    ax2.set_title("Top 10 Órgãos em Fragmentação Mensal de Empenhos PJ", fontsize=11.0, fontweight="bold")
    for b, q, val in zip(bars, top_org["qtd_meses_frag"], top_org["soma_valor"]):
        ax2.text(
            q + xmax * 0.015,
            b.get_y() + b.get_height() / 2,
            f"{fmt_int(q)} ({fmt_reais_curto(val)})",
            va="center",
            fontsize=8.2,
            fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(destino, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plotar_estudo_caso_4health(df_4h: pd.DataFrame, destino: Path) -> None:
    """Plota evolução anual (2021–2025) e série mensal da 4Health no FUNDES (Saúde)."""
    configurar_estilo_ufac()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.2), gridspec_kw={"width_ratios": [1.0, 1.35]})

    anual = (
        df_4h.groupby("ano", as_index=False)
        .agg(
            qtd=("valor_pago", "count"),
            soma_mi=("valor_pago", lambda s: s.sum() / 1e6),
            soma_dea_mi=("valor_pago", lambda s: s[df_4h.loc[s.index, "elemento_despesa_descricao"] == "Despesas de Exercicios Anteriores"].sum() / 1e6),
        )
        .sort_values("ano")
    )
    anual["soma_serv_mi"] = anual["soma_mi"] - anual["soma_dea_mi"]

    anos_str = anual["ano"].astype(str).to_numpy()
    b1 = ax1.bar(anos_str, anual["soma_serv_mi"], color=COR_UFAC_AZUL, label="Serviços PJ (Exercício Corrente)")
    b2 = ax1.bar(anos_str, anual["soma_dea_mi"], bottom=anual["soma_serv_mi"], color=COR_UFAC_AMARELO, edgecolor="#744210", label="Despesas de Exercícios Anteriores (DEA)")
    ax1.set_ylim(0, anual["soma_mi"].max() * 1.24)
    ax1.set_xlabel("Ano (Pandemia 2021 → Pós-Pandemia 2022–2025)", fontweight="bold")
    ax1.set_ylabel("Montante Pago no FUNDES (R$ Milhões)", fontweight="bold")
    ax1.set_title("4Health Serviços Médicos — Evolução Anual (R$ 38,08 mi)", fontsize=11.0, fontweight="bold")
    ax1.legend(frameon=True, fontsize=8.4, loc="upper left")
    for idx, row in anual.iterrows():
        ax1.text(
            idx,
            row["soma_mi"] + anual["soma_mi"].max() * 0.02,
            f"R$ {row['soma_mi']:.2f} mi\n({int(row['qtd'])} emp.)".replace(".", ","),
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
        )

    mensal = (
        df_4h.groupby("ano_mes", as_index=False)
        .agg(qtd=("valor_pago", "count"), soma_mi=("valor_pago", lambda s: s.sum() / 1e6))
        .sort_values("ano_mes")
    )
    x_m = np.arange(len(mensal))
    cores_m = [COR_DESTAQUE_ALERTA if q >= 5 else COR_UFAC_AZUL for q in mensal["qtd"]]
    ax2.bar(x_m, mensal["qtd"], color=cores_m, alpha=0.88)
    ax2.axhline(5, color=COR_DESTAQUE_ALERTA, linestyle="--", linewidth=1.5, label="Limiar fragmentação mensal (>= 5 emp./mês)")
    step = max(len(mensal) // 10, 1)
    ax2.set_xticks(x_m[::step])
    ax2.set_xticklabels(mensal["ano_mes"].iloc[::step], rotation=35, ha="right", fontsize=8.4)
    ax2.set_ylim(0, mensal["qtd"].max() * 1.22)
    ax2.set_xlabel("Mês de Empenho (2021–2025)", fontweight="bold")
    ax2.set_ylabel("Quantidade de Empenhos no Mês", fontweight="bold")
    ax2.set_title("Fragmentação Mensal de Empenhos — 4Health (FUNDES)", fontsize=11.0, fontweight="bold")
    ax2.legend(frameon=True, fontsize=8.5, loc="upper right")

    plt.tight_layout()
    fig.savefig(destino, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Carregando base positiva (400.010) e filtrando universo de contratações PJ...")
    df_limpo, _ = carregar_base_limpa()
    df_pos = filtrar_pagamentos_positivos(df_limpo)
    df_pj = filtrar_universo_contratacoes_pj(df_pos)
    print(f"Universo contratações PJ: {len(df_pj):,} pagamentos | R$ {df_pj['valor_pago'].sum()/1e9:.2f} bi")

    print("2/4 Executando Indicador A (Fragmentação Mensal >= 5 emp./mês) e Indicador B (Abaixo do Teto Legal)...")
    df_mensal = detectar_fragmentacao_mensal(df_pj, min_empenhos_mes=5)
    df_teto = detectar_potencial_fracionamento_teto(df_pj, min_empenhos_ano=3, fator_soma_minimo=1.5)

    df_mensal.to_csv(
        OUTPUTS_TABLES_DIR / "etapa6_fragmentacao_mensal_pj.csv",
        index=False,
        encoding="utf-8-sig",
    )
    df_teto.to_csv(
        OUTPUTS_TABLES_DIR / "etapa6_potencial_fracionamento_teto.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Subconjunto prioritário do Indicador B: 0% de citação a licitação/contrato nos históricos
    df_teto_sem_licit = df_teto[df_teto["pct_cita_licitacao"] == 0.0].copy()
    df_teto_sem_licit.head(50).to_csv(
        OUTPUTS_TABLES_DIR / "etapa6_top50_fracionamento_sem_licitacao.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("3/4 Gerando estudo de caso Saúde Pública (FUNDES) e 4Health Serviços Médicos...")
    df_4h = df_pj[df_pj["nome_credor"].str.contains("4HEALTH", case=False, na=False)].copy()
    df_4h_anual = (
        df_4h.groupby("ano", as_index=False)
        .agg(
            qtd_empenhos=("valor_pago", "count"),
            meses_ativos=("ano_mes", "nunique"),
            dias_ativos=("data_empenho", "nunique"),
            soma_valor_pago=("valor_pago", "sum"),
            mediana_valor=("valor_pago", "median"),
            max_valor=("valor_pago", "max"),
            pct_cita_licitacao=("cita_licitacao_ou_contrato", lambda s: round(float(s.mean()) * 100.0, 1)),
            pct_dea=("elemento_despesa_descricao", lambda s: round(float((s == "Despesas de Exercicios Anteriores").mean()) * 100.0, 1)),
        )
    )
    df_4h_anual.to_csv(
        OUTPUTS_TABLES_DIR / "etapa6_estudo_caso_4health_anual.csv",
        index=False,
        encoding="utf-8-sig",
    )
    df_4h[
        [
            "ano", "ano_mes", "data_empenho", "orgao", "numero_empenho", "nome_credor",
            "cnpj_cpf", "elemento_despesa_descricao", "valor_pago",
            "cita_licitacao_ou_contrato", "cita_dispensa_ou_inexig", "historico",
        ]
    ].sort_values(["data_empenho", "numero_empenho"]).to_csv(
        OUTPUTS_TABLES_DIR / "etapa6_estudo_caso_4health_registros.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Ranking de fragmentação mensal dentro da Saúde (FUNDES)
    df_mensal_fundes = df_mensal[df_mensal["orgao"].str.contains("SAÚDE|FUNDES", case=False, na=False)]
    top_credores_fundes = (
        df_mensal_fundes.groupby(["nome_credor", "cnpj_cpf"], as_index=False)
        .agg(
            meses_fragmentados=("ano_mes", "nunique"),
            total_empenhos_em_meses_frag=("qtd_empenhos_mes", "sum"),
            max_empenhos_um_mes=("qtd_empenhos_mes", "max"),
            soma_valor_frag=("soma_valor_mes", "sum"),
            pct_medio_cita_licitacao=("pct_cita_licitacao", "mean"),
        )
        .sort_values(["meses_fragmentados", "soma_valor_frag"], ascending=[False, False])
        .reset_index(drop=True)
    )
    top_credores_fundes.head(25).to_csv(
        OUTPUTS_TABLES_DIR / "etapa6_top25_fragmentacao_saude_fundes.csv",
        index=False,
        encoding="utf-8-sig",
    )

    resumo = {
        "universo_contratacoes_pj": int(len(df_pj)),
        "soma_universo_pj": round(float(df_pj["valor_pago"].sum()), 2),
        "tetos_dispensa_utilizados": TETOS_DISPENSA_POR_ANO,
        "qtd_ocorrencias_fragmentacao_mensal_ge5": int(len(df_mensal)),
        "credores_unicos_frag_mensal": int(df_mensal["credor_chave"].nunique()),
        "qtd_grupos_abaixo_teto_anual": int(len(df_teto)),
        "qtd_grupos_abaixo_teto_sem_citacao_licitacao": int(len(df_teto_sem_licit)),
        "soma_grupos_abaixo_teto_sem_citacao_licitacao": round(float(df_teto_sem_licit["soma_valor_ano"].sum()), 2),
        "caso_4health_qtd_pagamentos": int(len(df_4h)),
        "caso_4health_soma_total": round(float(df_4h["valor_pago"].sum()), 2),
        "caso_4health_meses_com_ge5_empenhos": int((df_4h.groupby("ano_mes").size() >= 5).sum()),
        "caso_4health_crescimento_2021_2025_vezes": round(
            float(
                df_4h_anual.loc[df_4h_anual["ano"] == 2025, "soma_valor_pago"].iloc[0]
                / df_4h_anual.loc[df_4h_anual["ano"] == 2021, "soma_valor_pago"].iloc[0]
            ),
            2,
        ),
    }
    with open(OUTPUTS_TABLES_DIR / "etapa6_resumo_fracionamento.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    print("4/4 Gerando figuras UFAC (300 dpi)...")
    plotar_panorama_fracionamento(
        df_teto,
        df_mensal,
        OUTPUTS_FIGURES_DIR / "etapa6_panorama_fracionamento_pj.png",
    )
    plotar_estudo_caso_4health(
        df_4h,
        OUTPUTS_FIGURES_DIR / "etapa6_estudo_caso_4health_saude.png",
    )

    print("\n=== RESUMO ETAPA 6 — FRAGMENTAÇÃO TEMPORAL E CASO 4HEALTH ===")
    print(json.dumps(resumo, indent=2, ensure_ascii=False))
    print("\n=== TOP 10 GRUPOS ABAIXO DO TETO SEM CITAÇÃO DE LICITAÇÃO ===")
    print(
        df_teto_sem_licit[["ano", "orgao", "nome_credor", "qtd_empenhos_ano", "max_valor", "soma_valor_ano", "razao_soma_sobre_teto"]]
        .head(10)
        .to_string(index=False)
    )
    print("\n=== TOP 10 CREDORES EM FRAGMENTAÇÃO MENSAL NA SAÚDE (FUNDES) ===")
    print(
        top_credores_fundes[["nome_credor", "meses_fragmentados", "max_empenhos_um_mes", "soma_valor_frag"]]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
