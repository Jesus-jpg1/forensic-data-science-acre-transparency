"""Execução reprodutível da Etapa 0 — Análise Exploratória de Dados (EDA) Local (2020–2025).

Atende diretamente ao Objetivo Específico 2 do TCC:
    Caracterizar estatisticamente o comportamento das despesas, avaliando sua
    distribuição, concentração, variabilidade e evolução temporal segundo órgão,
    favorecido (chave composta ['nome_credor', 'cnpj_cpf']) e classificação da despesa.

Gera tabelas em outputs/tables/ e figuras em alta resolução (paleta UFAC) em outputs/figures/.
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
import seaborn as sns

from src.config import (
    COR_DESTAQUE_ALERTA,
    COR_UFAC_AMARELO,
    COR_UFAC_AZUL,
    OUTPUTS_FIGURES_DIR,
    OUTPUTS_TABLES_DIR,
)
from src.ingestion import (
    auditar_base,
    carregar_base_limpa,
    criar_chave_credor,
    filtrar_pagamentos_positivos,
)
from src.visualization import configurar_estilo_ufac, formatar_ticks_log10_reais


def fmt_int(n: int | float) -> str:
    return f"{int(round(n)):,}".replace(",", ".")


def fmt_reais(v: float) -> str:
    return f"R$ {v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def calcular_gini(valores: np.ndarray) -> float:
    """Calcula índice de Gini para valores não negativos."""
    v = np.sort(np.asarray(valores, dtype=float))
    v = v[v >= 0]
    n = len(v)
    if n == 0 or v.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * v)) / (n * np.sum(v)) - (n + 1.0) / n)


def plotar_evolucao_anual(df_anual: pd.DataFrame, destino: Path) -> None:
    """Plota evolução anual do volume de transações e do montante pago (2020–2025)."""
    configurar_estilo_ufac()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))

    anos = df_anual["ano"].astype(str).to_numpy()
    qtd_pos = df_anual["pagamentos_positivos"].to_numpy()
    total_bi = df_anual["soma_valor_pago"].to_numpy() / 1e9

    b1 = ax1.bar(anos, qtd_pos, color=COR_UFAC_AZUL, alpha=0.9, edgecolor="#1A202C", linewidth=0.5)
    ax1.set_ylim(0, qtd_pos.max() * 1.18)
    ax1.set_xlabel("Ano", fontweight="bold")
    ax1.set_ylabel("Quantidade de Pagamentos Positivos", fontweight="bold")
    ax1.set_title("Volume Anual de Pagamentos (valor_pago > 0)", fontsize=11.5, fontweight="bold")
    for bar, val in zip(b1, qtd_pos):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + qtd_pos.max() * 0.02,
            fmt_int(val),
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    b2 = ax2.bar(anos, total_bi, color=COR_UFAC_AMARELO, alpha=0.95, edgecolor=COR_UFAC_AZUL, linewidth=1.2)
    ax2.set_ylim(0, total_bi.max() * 1.18)
    ax2.set_xlabel("Ano", fontweight="bold")
    ax2.set_ylabel("Montante Pago (R$ Bilhões)", fontweight="bold")
    ax2.set_title("Montante Anual Pago (2020–2025)", fontsize=11.5, fontweight="bold")
    for bar, val in zip(b2, total_bi):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + total_bi.max() * 0.02,
            f"R$ {val:.2f} bi".replace(".", ","),
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    fig.suptitle(
        "Evolução Temporal das Despesas Públicas do Estado do Acre (2020–2025)",
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(destino, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plotar_distribuicao_log10(df_pos: pd.DataFrame, destino: Path) -> None:
    """Plota distribuição em escala log10 com ticks iniciando estritamente em R$ 1."""
    configurar_estilo_ufac()
    vals = df_pos["valor_pago"]
    log_vals = np.log10(vals)
    mediana_v = float(vals.median())
    media_v = float(vals.mean())

    fig, ax = plt.subplots(figsize=(11.5, 4.9))
    sns.histplot(log_vals, bins=55, kde=True, color=COR_UFAC_AZUL, alpha=0.68, ax=ax)
    ax.axvline(
        np.log10(mediana_v),
        color=COR_UFAC_AMARELO,
        linestyle="--",
        linewidth=2.5,
        label=f"Mediana: {fmt_reais(mediana_v)}",
    )
    ax.axvline(
        np.log10(media_v),
        color=COR_DESTAQUE_ALERTA,
        linestyle="-",
        linewidth=2.5,
        label=f"Média: {fmt_reais(media_v)}",
    )

    formatar_ticks_log10_reais(ax, max_potencia=7)
    ax.set_xlim(0, 7.8)
    ax.set_xlabel("Valor Pago (Escala Log10 — iniciando em R$ 1)", fontweight="bold")
    ax.set_ylabel("Frequência de Transações", fontweight="bold")
    ax.set_title(
        f"Distribuição dos Pagamentos Positivos em Escala Logarítmica (n = {fmt_int(len(df_pos))})",
        fontsize=12.0,
        fontweight="bold",
    )
    ax.legend(frameon=True, fontsize=10, loc="upper right")
    plt.tight_layout()
    fig.savefig(destino, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plotar_perfil_credores_elementos(
    df_classe: pd.DataFrame,
    df_elem: pd.DataFrame,
    destino: Path,
) -> None:
    """Plota perfil de credores (Volume vs. Montante) e Top 8 elementos de despesa."""
    configurar_estilo_ufac()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4))

    top_classe = df_classe.head(6)
    x = np.arange(len(top_classe))
    w = 0.36
    b1 = ax1.bar(
        x - w / 2,
        top_classe["pct_transacoes"],
        width=w,
        color=COR_UFAC_AZUL,
        label="% Transações",
    )
    b2 = ax1.bar(
        x + w / 2,
        top_classe["pct_valor_pago"],
        width=w,
        color=COR_UFAC_AMARELO,
        edgecolor=COR_UFAC_AZUL,
        label="% Valor Pago",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(
        [c[:22] + "..." if len(c) > 25 else c for c in top_classe["classe_credor"]],
        fontsize=9.2,
        fontweight="bold",
        rotation=15,
        ha="right",
    )
    ymax = max(top_classe["pct_transacoes"].max(), top_classe["pct_valor_pago"].max())
    ax1.set_ylim(0, ymax * 1.18)
    ax1.set_ylabel("Participação (%)", fontweight="bold")
    ax1.set_title("Perfil dos Credores: Volume vs. Montante Pago", fontsize=11.5, fontweight="bold")
    ax1.legend(frameon=True)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", fontsize=8.3, fontweight="bold")

    top8 = df_elem.head(8).iloc[::-1]
    labels_top8 = [t[:36] + "..." if len(t) > 39 else t for t in top8["elemento_despesa_descricao"]]
    bars_t = ax2.barh(labels_top8, top8["qtd_transacoes"], color=COR_UFAC_AZUL, alpha=0.9)
    ax2.set_xlim(0, top8["qtd_transacoes"].max() * 1.22)
    ax2.set_xlabel("Quantidade de Transações", fontweight="bold")
    ax2.set_title("Top 8 Elementos de Despesa Mais Frequentes", fontsize=11.5, fontweight="bold")
    for b in bars_t:
        v = b.get_width()
        ax2.text(
            v + top8["qtd_transacoes"].max() * 0.015,
            b.get_y() + b.get_height() / 2,
            fmt_int(v),
            va="center",
            fontsize=8.8,
            fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(destino, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plotar_concentracao_orgaos_credores(
    df_orgaos: pd.DataFrame,
    valores_por_credor: np.ndarray,
    gini_credores: float,
    destino: Path,
) -> None:
    """Plota Top 10 órgãos por montante pago e Curva de Lorenz de concentração por credor."""
    configurar_estilo_ufac()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), gridspec_kw={"width_ratios": [1.3, 1.0]})

    top10 = df_orgaos.head(10).iloc[::-1]
    labels = [o[:38] + "..." if len(o) > 41 else o for o in top10["orgao"]]
    vals_bi = top10["soma_valor_pago"].to_numpy() / 1e9

    bars = ax1.barh(labels, vals_bi, color=COR_UFAC_AZUL, alpha=0.9)
    ax1.set_xlim(0, vals_bi.max() * 1.24)
    ax1.set_xlabel("Montante Pago (R$ Bilhões)", fontweight="bold")
    ax1.set_title("Top 10 Órgãos Consolidados por Montante Pago (2020–2025)", fontsize=11.2, fontweight="bold")
    for bar, v, pct in zip(bars, vals_bi, top10["pct_valor_pago"]):
        ax1.text(
            v + vals_bi.max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"R$ {v:.2f} bi ({pct:.1f}%)".replace(".", ","),
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )

    # Curva de Lorenz (credores ordenados do menor para o maior montante)
    v_ord = np.sort(valores_por_credor)
    cum_x = np.linspace(0, 100, len(v_ord) + 1)
    cum_y = np.concatenate([[0.0], np.cumsum(v_ord) / v_ord.sum() * 100.0])

    # Percentual concentrado pelo Top 1% de credores
    top1_idx = int(np.floor(0.99 * len(v_ord)))
    top1_share = (v_ord[top1_idx:].sum() / v_ord.sum()) * 100.0

    ax2.plot([0, 100], [0, 100], linestyle="--", color="#718096", linewidth=1.6, label="Igualdade perfeita")
    ax2.plot(cum_x, cum_y, color=COR_UFAC_AZUL, linewidth=2.6, label=f"Curva de Lorenz (Gini = {gini_credores:.4f})")
    ax2.fill_between(cum_x, cum_y, cum_x, color=COR_UFAC_AMARELO, alpha=0.28)
    ax2.annotate(
        f"Top 1% dos credores\nconcentra {top1_share:.1f}% do valor pago".replace(".", ","),
        xy=(99, 100 - top1_share),
        xytext=(38, 65),
        arrowprops={"arrowstyle": "->", "color": COR_DESTAQUE_ALERTA, "lw": 1.8},
        fontsize=9.2,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#FFFBEB", "ec": COR_UFAC_AMARELO},
    )
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 100)
    ax2.set_xlabel("% Acumulado de Credores (chave composta)", fontweight="bold")
    ax2.set_ylabel("% Acumulado do Montante Pago", fontweight="bold")
    ax2.set_title("Concentração Financeira por Credor (2020–2025)", fontsize=11.2, fontweight="bold")
    ax2.legend(frameon=True, loc="upper left")

    plt.tight_layout()
    fig.savefig(destino, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Carregando e higienizando base completa (2020–2025)...")
    df_limpo, df_aud_ingestao = carregar_base_limpa()
    aud = auditar_base(df_limpo)
    assert aud["chave_empenho_100_unica"], "ERRO: chave composta não é 100% única!"

    df_pos = filtrar_pagamentos_positivos(df_limpo)
    df_pos["credor_chave"] = criar_chave_credor(df_pos)

    # 1. Auditoria completa + perfil textual do campo 'historico'
    hist = df_limpo["historico"].fillna("").astype(str)
    palavras_hist = hist.str.split().str.len()
    chars_hist = hist.str.len()
    resumo_texto = {
        "n_registros": int(len(df_limpo)),
        "vazios_ou_nulos": int((hist.str.strip() == "").sum()),
        "mediana_palavras": float(palavras_hist.median()),
        "media_palavras": float(palavras_hist.mean()),
        "p90_palavras": float(palavras_hist.quantile(0.90)),
        "mediana_caracteres": float(chars_hist.median()),
        "media_caracteres": float(chars_hist.mean()),
        "p90_caracteres": float(chars_hist.quantile(0.90)),
    }

    # Concentração financeira por credor composto
    soma_por_credor = df_pos.groupby("credor_chave")["valor_pago"].sum()
    gini_credores = calcular_gini(soma_por_credor.to_numpy())
    top1_n = max(int(np.ceil(0.01 * len(soma_por_credor))), 1)
    top1_pct = float(soma_por_credor.nlargest(top1_n).sum() / soma_por_credor.sum() * 100.0)

    aud["gini_credores_positivos"] = round(gini_credores, 6)
    aud["top_1pct_credores_n"] = top1_n
    aud["top_1pct_credores_pct_valor"] = round(top1_pct, 2)
    aud["linhas_fisicas_csv"] = int(df_aud_ingestao["linhas_fisicas"].sum())
    aud["linhas_descartadas_csv"] = int(df_aud_ingestao["diferenca_descartada"].sum())

    with open(OUTPUTS_TABLES_DIR / "eda_auditoria_base.json", "w", encoding="utf-8") as f:
        json.dump(aud, f, indent=2, ensure_ascii=False)
    with open(OUTPUTS_TABLES_DIR / "eda_resumo_historico_texto.json", "w", encoding="utf-8") as f:
        json.dump(resumo_texto, f, indent=2, ensure_ascii=False)

    # 2. Evolução anual (2020–2025)
    totais_ano = df_limpo.groupby("ano").size().rename("total_transacoes")
    pos_ano = df_pos.groupby("ano").agg(
        pagamentos_positivos=("valor_pago", "count"),
        soma_valor_pago=("valor_pago", "sum"),
        mediana_valor_pago=("valor_pago", "median"),
        media_valor_pago=("valor_pago", "mean"),
        desvio_padrao=("valor_pago", "std"),
        p25=("valor_pago", lambda s: s.quantile(0.25)),
        p75=("valor_pago", lambda s: s.quantile(0.75)),
        orgaos_unicos=("orgao", "nunique"),
        credores_compostos_unicos=("credor_chave", "nunique"),
    )
    pos_ano["iqr"] = pos_ano["p75"] - pos_ano["p25"]
    df_anual = pd.concat([totais_ano, pos_ano], axis=1).reset_index()
    df_anual.to_csv(OUTPUTS_TABLES_DIR / "eda_evolucao_anual.csv", index=False, encoding="utf-8-sig")

    # 3. Top Órgãos Consolidados
    total_pago_global = float(df_pos["valor_pago"].sum())
    df_orgaos = (
        df_pos.groupby("orgao", as_index=False)
        .agg(
            qtd_pagamentos=("valor_pago", "count"),
            soma_valor_pago=("valor_pago", "sum"),
            mediana_valor_pago=("valor_pago", "median"),
            credores_unicos=("credor_chave", "nunique"),
        )
        .sort_values("soma_valor_pago", ascending=False)
        .reset_index(drop=True)
    )
    df_orgaos["pct_valor_pago"] = (df_orgaos["soma_valor_pago"] / total_pago_global * 100.0).round(2)
    df_orgaos["pct_transacoes"] = (df_orgaos["qtd_pagamentos"] / len(df_pos) * 100.0).round(2)
    df_orgaos.to_csv(OUTPUTS_TABLES_DIR / "eda_top_orgaos.csv", index=False, encoding="utf-8-sig")

    # 4. Top Credores (chave composta ['nome_credor', 'cnpj_cpf'])
    df_credores = (
        df_pos.groupby(["nome_credor", "cnpj_cpf", "classe_credor"], dropna=False, as_index=False)
        .agg(
            qtd_pagamentos=("valor_pago", "count"),
            qtd_orgaos=("orgao", "nunique"),
            soma_valor_pago=("valor_pago", "sum"),
            mediana_valor_pago=("valor_pago", "median"),
        )
        .sort_values("soma_valor_pago", ascending=False)
        .reset_index(drop=True)
    )
    df_credores["pct_valor_pago"] = (df_credores["soma_valor_pago"] / total_pago_global * 100.0).round(2)
    df_credores.head(50).to_csv(OUTPUTS_TABLES_DIR / "eda_top_credores.csv", index=False, encoding="utf-8-sig")

    # 5. Perfil por classe_credor (base positiva)
    df_classe = (
        df_pos.assign(classe_credor=df_pos["classe_credor"].fillna("Não Informado"))
        .groupby("classe_credor", as_index=False)
        .agg(qtd_transacoes=("valor_pago", "count"), soma_valor_pago=("valor_pago", "sum"))
        .sort_values("soma_valor_pago", ascending=False)
        .reset_index(drop=True)
    )
    df_classe["pct_transacoes"] = (df_classe["qtd_transacoes"] / len(df_pos) * 100.0).round(2)
    df_classe["pct_valor_pago"] = (df_classe["soma_valor_pago"] / total_pago_global * 100.0).round(2)
    df_classe.to_csv(OUTPUTS_TABLES_DIR / "eda_classe_credor.csv", index=False, encoding="utf-8-sig")

    # 6. Top Elementos de Despesa
    df_elem = (
        df_pos.assign(elemento_despesa_descricao=df_pos["elemento_despesa_descricao"].fillna("Não Informado"))
        .groupby("elemento_despesa_descricao", as_index=False)
        .agg(
            qtd_transacoes=("valor_pago", "count"),
            soma_valor_pago=("valor_pago", "sum"),
            mediana_valor_pago=("valor_pago", "median"),
        )
        .sort_values("qtd_transacoes", ascending=False)
        .reset_index(drop=True)
    )
    df_elem["pct_transacoes"] = (df_elem["qtd_transacoes"] / len(df_pos) * 100.0).round(2)
    df_elem["pct_valor_pago"] = (df_elem["soma_valor_pago"] / total_pago_global * 100.0).round(2)
    df_elem.head(30).to_csv(OUTPUTS_TABLES_DIR / "eda_top_elementos_despesa.csv", index=False, encoding="utf-8-sig")

    # 7. Figuras UFAC 300 dpi
    plotar_evolucao_anual(df_anual, OUTPUTS_FIGURES_DIR / "eda_evolucao_anual_despesas.png")
    plotar_distribuicao_log10(df_pos, OUTPUTS_FIGURES_DIR / "eda_distribuicao_log10_valor_pago.png")
    plotar_perfil_credores_elementos(df_classe, df_elem, OUTPUTS_FIGURES_DIR / "eda_perfil_credores_e_elementos.png")
    plotar_concentracao_orgaos_credores(
        df_orgaos,
        soma_por_credor.to_numpy(),
        gini_credores,
        OUTPUTS_FIGURES_DIR / "eda_concentracao_orgaos_credores.png",
    )

    print("\n=== RESUMO EDA LOCAL (2020–2025) ===")
    print(json.dumps(aud, indent=2, ensure_ascii=False))
    print("\n=== PERFIL TEXTUAL DO CAMPO 'historico' ===")
    print(json.dumps(resumo_texto, indent=2, ensure_ascii=False))
    print("\n=== EVOLUÇÃO ANUAL ===")
    print(df_anual[["ano", "total_transacoes", "pagamentos_positivos", "soma_valor_pago", "mediana_valor_pago", "media_valor_pago"]].to_string(index=False))
    print("\n=== TOP 5 ÓRGÃOS POR MONTANTE PAGO ===")
    print(df_orgaos[["orgao", "qtd_pagamentos", "soma_valor_pago", "pct_valor_pago"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
