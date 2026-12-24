"""Execução reprodutível da Etapa 1 — Triagem Estatística pela Lei de Benford (D1).

Executa a avaliação em três níveis complementares:
1. Global (2020–2025, n = 400.010 pagamentos positivos)
2. Anual (2020 a 2025, evolução temporal dos desvios e MAD)
3. Por órgão consolidado (n >= 100, após padronização ortográfica auditável)

Gera tabelas em outputs/tables/ e gráficos em alta resolução (paleta UFAC) em outputs/figures/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Garante importação do pacote src a partir da raiz do repositório
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.benford import (
    classificar_mad_nigrini,
    extrair_primeiro_digito,
    testar_benford_d1,
    testar_benford_por_ano,
    testar_benford_por_orgao,
)
from src.config import (
    BENFORD_MIN_N_ORGAO,
    BENFORD_Z_CRITICO,
    COR_DESTAQUE_ALERTA,
    COR_UFAC_AMARELO,
    COR_UFAC_AZUL,
    OUTPUTS_FIGURES_DIR,
    OUTPUTS_TABLES_DIR,
)
from src.ingestion import auditar_base, carregar_base_limpa, filtrar_pagamentos_positivos
from src.visualization import configurar_estilo_ufac


def formatar_inteiro_pt(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


def plotar_benford_global(tabela: pd.DataFrame, resumo: dict, destino: Path) -> None:
    """Plota comparação entre distribuição observada (barras) e Lei de Benford (linha)."""
    configurar_estilo_ufac()
    fig, ax = plt.subplots(figsize=(10.5, 5.5))

    digitos = tabela["digito"].to_numpy()
    obs_pct = tabela["prop_observada"].to_numpy() * 100.0
    esp_pct = tabela["prop_esperada"].to_numpy() * 100.0
    sinalizado = tabela["sinalizado_z"].to_numpy()

    cores = [
        COR_DESTAQUE_ALERTA if s and (o > e) else COR_UFAC_AZUL
        for s, o, e in zip(sinalizado, obs_pct, esp_pct)
    ]

    bars = ax.bar(
        digitos,
        obs_pct,
        width=0.62,
        color=cores,
        alpha=0.88,
        edgecolor="#1A202C",
        linewidth=0.6,
        label="Observado (valor_pago > 0)",
    )
    ax.plot(
        digitos,
        esp_pct,
        color=COR_UFAC_AMARELO,
        marker="o",
        linewidth=2.6,
        markersize=7.5,
        markeredgecolor="#1A202C",
        label="Esperado (Lei de Benford - D1)",
        zorder=5,
    )

    for bar, o, z in zip(bars, obs_pct, tabela["z_score"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            o + 0.65,
            f"{o:.1f}%\n(Z={z:+.1f})",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    ax.set_xticks(digitos)
    ax.set_ylim(0, max(obs_pct.max(), esp_pct.max()) * 1.24)
    ax.set_xlabel("Primeiro Dígito Significativo (D1)", fontweight="bold")
    ax.set_ylabel("Frequência Relativa (%)", fontweight="bold")
    ax.set_title(
        f"Lei de Benford (1º Dígito) — Despesas Pagas do Estado do Acre (2020–2025)\n"
        f"n = {formatar_inteiro_pt(resumo['n'])} | MAD = {resumo['mad']:.4f} "
        f"({resumo['classificacao_mad_nigrini']})",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True, loc="upper right")
    plt.tight_layout()
    fig.savefig(destino, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plotar_painel_anual(
    df_digitos_anual: pd.DataFrame,
    df_resumo_anual: pd.DataFrame,
    destino: Path,
) -> None:
    """Plota painel 2x3 comparando D1 observado vs Lei de Benford para cada ano (2020–2025)."""
    configurar_estilo_ufac()
    anos = df_resumo_anual["ano"].tolist()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), sharex=True, sharey=True)
    axes_flat = axes.flatten()

    ymax = max(
        df_digitos_anual["prop_observada"].max(),
        df_digitos_anual["prop_esperada"].max(),
    ) * 100.0 * 1.22

    for ax, ano in zip(axes_flat, anos):
        tab = df_digitos_anual[df_digitos_anual["ano"] == ano].sort_values("digito")
        res = df_resumo_anual[df_resumo_anual["ano"] == ano].iloc[0]

        digitos = tab["digito"].to_numpy()
        obs_pct = tab["prop_observada"].to_numpy() * 100.0
        esp_pct = tab["prop_esperada"].to_numpy() * 100.0
        sinalizado = tab["sinalizado_z"].to_numpy()

        cores = [
            COR_DESTAQUE_ALERTA if s and (o > e) else COR_UFAC_AZUL
            for s, o, e in zip(sinalizado, obs_pct, esp_pct)
        ]

        bars = ax.bar(
            digitos,
            obs_pct,
            width=0.64,
            color=cores,
            alpha=0.88,
            edgecolor="#1A202C",
            linewidth=0.5,
            label="Observado (excesso |Z|>2,57 em vermelho)",
        )
        ax.plot(
            digitos,
            esp_pct,
            color=COR_UFAC_AMARELO,
            marker="o",
            linewidth=2.2,
            markersize=5.5,
            markeredgecolor="#1A202C",
            label="Esperado (Benford D1)",
            zorder=5,
        )

        for bar, o, s, e in zip(bars, obs_pct, sinalizado, esp_pct):
            if s and (o > e):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    o + 0.65,
                    f"+{o - e:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                    color=COR_DESTAQUE_ALERTA,
                )

        ax.set_xticks(digitos)
        ax.set_ylim(0, ymax)
        ax.set_title(
            f"{ano}  |  n = {formatar_inteiro_pt(res['n'])}  |  MAD = {res['mad']:.4f}",
            fontsize=10.5,
            fontweight="bold",
            pad=6,
        )
        ax.tick_params(axis="both", labelsize=9)

    for ax in axes[1, :]:
        ax.set_xlabel("Primeiro Dígito Significativo (D1)", fontweight="bold")
    for ax in axes[:, 0]:
        ax.set_ylabel("Frequência Relativa (%)", fontweight="bold")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=2,
        frameon=True,
        fontsize=9.5,
    )
    fig.suptitle(
        "Lei de Benford (1º Dígito) por Ano — Despesas Pagas do Estado do Acre (2020–2025)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(destino, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plotar_evolucao_desvios_anuais(
    df_digitos_anual: pd.DataFrame,
    df_resumo_anual: pd.DataFrame,
    destino: Path,
) -> None:
    """Plota heatmap dos desvios (p.p.) Ano x Dígito e evolução anual do MAD (2020–2025)."""
    configurar_estilo_ufac()
    fig, (ax_hm, ax_mad) = plt.subplots(
        1, 2, figsize=(14.0, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    matriz_desvio = df_digitos_anual.pivot(index="ano", columns="digito", values="desvio_pp")
    matriz_sig = df_digitos_anual.pivot(index="ano", columns="digito", values="sinalizado_z")

    annot_labels = matriz_desvio.copy().astype(object)
    for ano in matriz_desvio.index:
        for d in matriz_desvio.columns:
            val = matriz_desvio.loc[ano, d]
            sig = "*" if bool(matriz_sig.loc[ano, d]) else ""
            annot_labels.loc[ano, d] = f"{val:+.1f}{sig}"

    vmax = max(abs(matriz_desvio.min().min()), abs(matriz_desvio.max().max()), 1.5)
    sns.heatmap(
        matriz_desvio,
        annot=annot_labels,
        fmt="",
        cmap="RdBu_r",
        center=0.0,
        vmin=-vmax,
        vmax=vmax,
        linewidths=0.6,
        linecolor="#FFFFFF",
        cbar_kws={"label": "Desvio Observado - Esperado (p.p.)"},
        annot_kws={"fontsize": 8.3, "fontweight": "bold"},
        ax=ax_hm,
    )
    ax_hm.set_title(
        "Desvios por Ano e Dígito (p.p.)\n(* indica |Z| > 2,57)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax_hm.set_xlabel("Primeiro Dígito Significativo (D1)", fontweight="bold")
    ax_hm.set_ylabel("Ano", fontweight="bold")
    ax_hm.tick_params(axis="y", rotation=0)

    anos = df_resumo_anual["ano"].to_numpy()
    mads = df_resumo_anual["mad"].to_numpy()

    ax_mad.plot(
        anos,
        mads,
        color=COR_UFAC_AZUL,
        marker="o",
        linewidth=2.6,
        markersize=8.5,
        markerfacecolor=COR_UFAC_AMARELO,
        markeredgecolor=COR_UFAC_AZUL,
        markeredgewidth=1.8,
        label="MAD anual (D1)",
        zorder=5,
    )
    for ano, mad in zip(anos, mads):
        ax_mad.text(
            ano,
            mad + 0.00055,
            f"{mad:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#1A202C",
        )

    ax_mad.axhline(
        0.006,
        color="#2F855A",
        linestyle="--",
        linewidth=1.6,
        label="Estreita (<= 0,006)",
    )
    ax_mad.axhline(
        0.012,
        color=COR_UFAC_AMARELO,
        linestyle=":",
        linewidth=2.0,
        label="Aceitável (<= 0,012)",
    )
    ax_mad.axhline(
        0.015,
        color=COR_DESTAQUE_ALERTA,
        linestyle="--",
        linewidth=1.6,
        label="Não conformidade (> 0,015)",
    )

    ax_mad.set_xticks(anos)
    ax_mad.set_ylim(0, max(0.017, mads.max() * 1.25))
    ax_mad.set_xlabel("Ano", fontweight="bold")
    ax_mad.set_ylabel("MAD — Desvio Médio Absoluto", fontweight="bold")
    ax_mad.set_title(
        "Evolução Anual do MAD (Nigrini, 2012)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax_mad.legend(frameon=True, fontsize=8.4, loc="upper left")

    fig.suptitle(
        "Dinâmica Temporal dos Desvios da Lei de Benford — Acre (2020–2025)",
        fontsize=13.0,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(destino, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plotar_top_orgaos_mad(df_orgaos: pd.DataFrame, destino: Path, top_n: int = 15) -> None:
    """Plota ranking dos órgãos consolidados (n >= 100) com maior MAD na Lei de Benford."""
    configurar_estilo_ufac()
    top = df_orgaos.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(11.8, 6.4))
    labels = [
        f"{o[:42]}... (n={formatar_inteiro_pt(n)})"
        if len(o) > 45
        else f"{o} (n={formatar_inteiro_pt(n)})"
        for o, n in zip(top["orgao"], top["n"])
    ]

    bars = ax.barh(labels, top["mad"], color=COR_UFAC_AZUL, alpha=0.9)
    ax.axvline(
        0.015,
        color=COR_DESTAQUE_ALERTA,
        linestyle="--",
        linewidth=1.8,
        label="Limiar Nigrini: Não conformidade (0,015)",
    )
    ax.axvline(
        0.012,
        color=COR_UFAC_AMARELO,
        linestyle=":",
        linewidth=2.0,
        label="Limiar Nigrini: Aceitável (0,012)",
    )

    for bar, val in zip(bars, top["mad"]):
        ax.text(
            val + top["mad"].max() * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_xlim(0, top["mad"].max() * 1.16)
    ax.set_xlabel("MAD — Desvio Médio Absoluto (D1)", fontweight="bold")
    ax.set_title(
        f"Top {top_n} Órgãos Consolidados por Desvio da Lei de Benford (MAD, n >= {BENFORD_MIN_N_ORGAO})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.legend(frameon=True, loc="lower right")
    plt.tight_layout()
    fig.savefig(destino, dpi=300, bbox_inches="tight")
    plt.close(fig)


def construir_contexto_anual_d4_d7(df_pos: pd.DataFrame) -> pd.DataFrame:
    """Resume evolução anual da participação de Diárias e Auxílios nos dígitos 4 e 7."""
    elementos_alvo = [
        "Diarias - Civil",
        "Diarias - Militar",
        "Outros Auxilios Financeiros a Pessoas Fisicas",
        "Auxilio Financeiro a Estudantes",
    ]
    rows = []
    for digito in [4, 7]:
        sub_d = df_pos[df_pos["d1"] == digito]
        for ano, grupo in sub_d.groupby("ano", sort=True):
            total_ano_d = len(grupo)
            for elem in elementos_alvo:
                qtd = int((grupo["elemento_despesa_descricao"] == elem).sum())
                rows.append(
                    {
                        "digito": digito,
                        "ano": int(ano),
                        "elemento_despesa_descricao": elem,
                        "qtd_transacoes": qtd,
                        "total_transacoes_digito_ano": total_ano_d,
                        "pct_no_digito_ano": round((qtd / total_ano_d) * 100.0, 2)
                        if total_ano_d
                        else 0.0,
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    OUTPUTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Carregando e higienizando base completa (2020–2025) com padronização de órgãos...")
    df_limpo, _ = carregar_base_limpa()
    aud = auditar_base(df_limpo)
    assert aud["chave_empenho_100_unica"], (
        f"Falha de unicidade na chave composta: {aud['chaves_unicas_empenho']} != {aud['total_registros']}"
    )
    print(
        f"Auditoria OK | registros={aud['total_registros']:,} | colunas={aud['total_colunas']} | "
        f"chaves_unicas={aud['chaves_unicas_empenho']:,} (100% única) | "
        f"orgaos_consolidados={aud['orgaos_unicos']}"
    )

    df_pos = filtrar_pagamentos_positivos(df_limpo)
    df_pos["d1"] = extrair_primeiro_digito(df_pos["valor_pago"])
    print(f"Pagamentos positivos filtrados (valor_pago > 0): {len(df_pos):,}")

    # 1. Benford Global (2020–2025)
    tabela_global, resumo_global = testar_benford_d1(
        df_pos["valor_pago"], z_critico=BENFORD_Z_CRITICO
    )
    tabela_global.to_csv(
        OUTPUTS_TABLES_DIR / "benford_d1_global.csv", index=False, encoding="utf-8-sig"
    )
    with open(OUTPUTS_TABLES_DIR / "benford_d1_resumo_global.json", "w", encoding="utf-8") as f:
        json.dump(resumo_global, f, indent=2, ensure_ascii=False)

    # 2. Benford Anual (2020 a 2025)
    df_resumo_anual, df_digitos_anual = testar_benford_por_ano(
        df_pos, coluna_valor="valor_pago", z_critico=BENFORD_Z_CRITICO
    )
    df_resumo_anual.to_csv(
        OUTPUTS_TABLES_DIR / "benford_d1_por_ano_resumo.csv",
        index=False,
        encoding="utf-8-sig",
    )
    df_digitos_anual.to_csv(
        OUTPUTS_TABLES_DIR / "benford_d1_por_ano_digitos.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 3. Benford por Órgão Consolidado (n >= 100)
    df_orgaos = testar_benford_por_orgao(
        df_pos,
        coluna_valor="valor_pago",
        min_n=BENFORD_MIN_N_ORGAO,
        z_critico=BENFORD_Z_CRITICO,
    )
    df_orgaos.to_csv(
        OUTPUTS_TABLES_DIR / "benford_d1_por_orgao.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 4. Contexto descritivo dos dígitos com desvio positivo sinalizado (global e anual D4/D7)
    digitos_excesso = tabela_global.loc[
        tabela_global["sinalizado_z"] & (tabela_global["desvio_pp"] > 0), "digito"
    ].tolist()

    contexto_rows = []
    for d in digitos_excesso:
        sub = df_pos[df_pos["d1"] == d]
        top_elem = sub["elemento_despesa_descricao"].value_counts().head(5)
        for elem, qtd in top_elem.items():
            contexto_rows.append(
                {
                    "digito": d,
                    "elemento_despesa_descricao": elem,
                    "qtd_transacoes_no_digito": int(qtd),
                    "pct_dentro_do_digito": round((qtd / len(sub)) * 100.0, 2),
                }
            )
    if contexto_rows:
        pd.DataFrame(contexto_rows).to_csv(
            OUTPUTS_TABLES_DIR / "benford_d1_contexto_excesso.csv",
            index=False,
            encoding="utf-8-sig",
        )

    df_contexto_anual = construir_contexto_anual_d4_d7(df_pos)
    df_contexto_anual.to_csv(
        OUTPUTS_TABLES_DIR / "benford_d1_contexto_anual_d4_d7.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 5. Gráficos UFAC (300 dpi)
    plotar_benford_global(
        tabela_global,
        resumo_global,
        OUTPUTS_FIGURES_DIR / "benford_d1_global.png",
    )
    plotar_painel_anual(
        df_digitos_anual,
        df_resumo_anual,
        OUTPUTS_FIGURES_DIR / "benford_d1_painel_anual_2020_2025.png",
    )
    plotar_evolucao_desvios_anuais(
        df_digitos_anual,
        df_resumo_anual,
        OUTPUTS_FIGURES_DIR / "benford_d1_evolucao_desvios_anuais.png",
    )
    plotar_top_orgaos_mad(
        df_orgaos,
        OUTPUTS_FIGURES_DIR / "benford_d1_top15_orgaos_mad.png",
        top_n=15,
    )

    # 6. Impressão resumida para conferência
    print("\n=== RESUMO GLOBAL — LEI DE BENFORD (D1) ===")
    print(json.dumps(resumo_global, indent=2, ensure_ascii=False))
    print("\n=== RESUMO ANUAL (2020–2025) ===")
    print(df_resumo_anual.to_string(index=False))
    print(f"\n=== ÓRGÃOS CONSOLIDADOS AVALIADOS (n >= {BENFORD_MIN_N_ORGAO}): {len(df_orgaos)} ===")
    print("Distribuição por classificação MAD (Nigrini):")
    print(df_orgaos["classificacao_mad"].value_counts().to_string())
    print("\nTop 10 órgãos consolidados por MAD:")
    print(
        df_orgaos[["orgao", "n", "mad", "qtd_digitos_sinalizados", "digitos_sinalizados"]]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
