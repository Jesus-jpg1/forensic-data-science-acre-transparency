"""Execução reprodutível da Etapa 2 — Aprendizado Não Supervisionado (ISO + LOF).

Modelos (Seção 3.3 do CONTEXTO_TCC.md):
- Isolation Forest (global): sobre log10_valor_pago, log10_freq_credor_orgao e
  razao_concentracao_orgao padronizados (contamination=0.01, random_state=42).
- Local Outlier Factor (por órgão consolidado): n_neighbors=20, variáveis
  padronizadas por órgão, sinalização para LOF > 1.5.

Nota epistemológica:
    Todas as saídas representam exclusivamente sinalizações / candidatos a
    anomalia para análise contextual posterior (Etapas 3 a 5).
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

from src.anomaly_models import (
    construir_atributos_quantitativos,
    executar_isolation_forest,
    executar_lof_por_orgao,
)
from src.config import (
    COR_DESTAQUE_ALERTA,
    COR_NEUTRA,
    COR_UFAC_AMARELO,
    COR_UFAC_AZUL,
    ISO_CONTAMINATION,
    LOF_N_NEIGHBORS,
    LOF_THRESHOLD,
    OUTPUTS_FIGURES_DIR,
    OUTPUTS_TABLES_DIR,
    RANDOM_STATE,
)
from src.ingestion import auditar_base, carregar_base_limpa, filtrar_pagamentos_positivos
from src.visualization import configurar_estilo_ufac, formatar_ticks_log10_reais


def fmt_int(n: int | float) -> str:
    return f"{int(round(n)):,}".replace(",", ".")


def plotar_dispersao_iso_lof(df: pd.DataFrame, destino: Path) -> None:
    """Plota espaço de atributos log10(valor_pago) vs log10(freq) destacando concordância."""
    configurar_estilo_ufac()
    fig, ax = plt.subplots(figsize=(11.5, 5.8))

    # Amostra estratificada apenas dos normais para manter o gráfico leve e legível
    normais = df[~df["iso_sinalizado"] & ~df["lof_sinalizado"]]
    amostra_norm = normais.sample(n=min(35000, len(normais)), random_state=RANDOM_STATE)
    apenas_lof = df[~df["iso_sinalizado"] & df["lof_sinalizado"]]
    apenas_iso = df[df["iso_sinalizado"] & ~df["lof_sinalizado"]]
    ambos = df[df["ambos_iso_lof"]]

    ax.scatter(
        amostra_norm["log10_valor_pago"],
        amostra_norm["log10_freq_credor_orgao"],
        s=5,
        alpha=0.14,
        color="#CBD5E0",
        label=f"Não sinalizados (amostra de {fmt_int(len(normais))})",
        rasterized=True,
    )
    ax.scatter(
        apenas_lof["log10_valor_pago"],
        apenas_lof["log10_freq_credor_orgao"],
        s=9,
        alpha=0.35,
        color=COR_UFAC_AZUL,
        label=f"Apenas LOF > {LOF_THRESHOLD} ({fmt_int(len(apenas_lof))})",
        rasterized=True,
    )
    ax.scatter(
        apenas_iso["log10_valor_pago"],
        apenas_iso["log10_freq_credor_orgao"],
        s=14,
        alpha=0.65,
        color=COR_UFAC_AMARELO,
        edgecolor="#744210",
        linewidth=0.25,
        label=f"Apenas Isolation Forest ({fmt_int(len(apenas_iso))})",
        rasterized=True,
    )
    ax.scatter(
        ambos["log10_valor_pago"],
        ambos["log10_freq_credor_orgao"],
        s=22,
        alpha=0.88,
        color=COR_DESTAQUE_ALERTA,
        edgecolor="#1A202C",
        linewidth=0.35,
        label=f"Concordância ISO ∩ LOF ({fmt_int(len(ambos))})",
        zorder=5,
    )

    formatar_ticks_log10_reais(ax, max_potencia=7)
    ax.set_xlim(0, 7.9)
    ax.set_xlabel("Valor Pago (Escala Log10 — iniciando em R$ 1)", fontweight="bold")
    ax.set_ylabel("Log10(Frequência do Credor no Órgão)", fontweight="bold")
    ax.set_title(
        "Mapa de Sinalizações Não Supervisionadas: Isolation Forest (Global) × LOF (Por Órgão)",
        fontsize=12.0,
        fontweight="bold",
        pad=10,
    )
    ax.legend(frameon=True, loc="upper left", markerscale=1.4, fontsize=9.0)
    plt.tight_layout()
    fig.savefig(destino, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plotar_concordancia_e_anual(
    contagens: dict,
    df_anual: pd.DataFrame,
    destino: Path,
) -> None:
    """Plota resumo de concordância ISO x LOF e evolução anual das taxas de sinalização."""
    configurar_estilo_ufac()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.0, 1.25]})

    categorias = ["Apenas ISO\n(Global)", "Apenas LOF\n(Por Órgão)", "Concordância\nISO ∩ LOF"]
    valores = [
        contagens["apenas_iso"],
        contagens["apenas_lof"],
        contagens["ambos_iso_lof"],
    ]
    cores = [COR_UFAC_AMARELO, COR_UFAC_AZUL, COR_DESTAQUE_ALERTA]

    bars = ax1.bar(categorias, valores, color=cores, alpha=0.92, edgecolor="#1A202C", linewidth=0.7)
    ax1.set_ylim(0, max(valores) * 1.22)
    ax1.set_ylabel("Quantidade de Pagamentos Sinalizados", fontweight="bold")
    ax1.set_title(
        f"Concordância entre Métodos (n = {fmt_int(contagens['total_positivos'])})",
        fontsize=11.2,
        fontweight="bold",
    )
    for bar, val in zip(bars, valores):
        pct = (val / contagens["total_positivos"]) * 100.0
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(valores) * 0.025,
            f"{fmt_int(val)}\n({pct:.2f}%)".replace(".", ","),
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    anos = df_anual["ano"].to_numpy()
    ax2.plot(
        anos,
        df_anual["taxa_iso_pct"],
        marker="o",
        linewidth=2.4,
        color=COR_UFAC_AMARELO,
        markeredgecolor="#744210",
        label="Isolation Forest (%)",
    )
    ax2.plot(
        anos,
        df_anual["taxa_lof_pct"],
        marker="s",
        linewidth=2.4,
        color=COR_UFAC_AZUL,
        label=f"LOF > {LOF_THRESHOLD} (%)",
    )
    ax2.plot(
        anos,
        df_anual["taxa_ambos_pct"],
        marker="^",
        linewidth=2.6,
        color=COR_DESTAQUE_ALERTA,
        label="Concordância ISO ∩ LOF (%)",
    )
    for a, y in zip(anos, df_anual["taxa_ambos_pct"]):
        ax2.text(a, y + 0.15, f"{y:.2f}%".replace(".", ","), ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=COR_DESTAQUE_ALERTA)

    ax2.set_xticks(anos)
    ax2.set_ylim(0, max(df_anual["taxa_lof_pct"].max(), df_anual["taxa_iso_pct"].max()) * 1.25)
    ax2.set_xlabel("Ano", fontweight="bold")
    ax2.set_ylabel("Taxa de Sinalização (% dos pagamentos do ano)", fontweight="bold")
    ax2.set_title("Evolução Anual das Sinalizações (2020–2025)", fontsize=11.2, fontweight="bold")
    ax2.legend(frameon=True, loc="upper left")

    plt.tight_layout()
    fig.savefig(destino, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plotar_top_orgaos_consenso(df_orgaos: pd.DataFrame, destino: Path, top_n: int = 15) -> None:
    """Plota Top 15 órgãos consolidados com maior número de sinalizações consensuais (ISO ∩ LOF)."""
    configurar_estilo_ufac()
    top = df_orgaos.sort_values(["qtd_ambos_iso_lof", "taxa_ambos_pct"], ascending=False).head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    labels = [
        f"{o[:42]}... (n={fmt_int(n)})" if len(o) > 45 else f"{o} (n={fmt_int(n)})"
        for o, n in zip(top["orgao"], top["qtd_pagamentos"])
    ]
    bars = ax.barh(labels, top["qtd_ambos_iso_lof"], color=COR_UFAC_AZUL, alpha=0.92)
    xmax = max(top["qtd_ambos_iso_lof"].max(), 1)
    ax.set_xlim(0, xmax * 1.24)
    ax.set_xlabel("Quantidade de Sinalizações Consensuais (ISO ∩ LOF)", fontweight="bold")
    ax.set_title(
        f"Top {top_n} Órgãos Consolidados por Sinalizações em Concordância (ISO ∩ LOF)",
        fontsize=11.5,
        fontweight="bold",
    )
    for bar, q, pct in zip(bars, top["qtd_ambos_iso_lof"], top["taxa_ambos_pct"]):
        ax.text(
            q + xmax * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{fmt_int(q)} ({pct:.2f}%)".replace(".", ","),
            va="center",
            fontsize=8.6,
            fontweight="bold",
        )
    plt.tight_layout()
    fig.savefig(destino, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1/5 Carregando base consolidada (2020–2025) e filtrando valor_pago > 0...")
    df_limpo, _ = carregar_base_limpa()
    aud = auditar_base(df_limpo)
    assert aud["chave_empenho_100_unica"], "ERRO: chave composta não é 100% única!"

    df_pos = filtrar_pagamentos_positivos(df_limpo)
    df_feat = construir_atributos_quantitativos(df_pos)
    print(f"Pagamentos positivos prontos para modelagem: {len(df_feat):,} | Órgãos: {df_feat['orgao'].nunique()}")

    print(f"2/5 Executando Isolation Forest (contamination={ISO_CONTAMINATION}, random_state={RANDOM_STATE})...")
    res_iso = executar_isolation_forest(
        df_feat,
        contamination=ISO_CONTAMINATION,
        random_state=RANDOM_STATE,
    )

    print(f"3/5 Executando Local Outlier Factor por órgão (n_neighbors={LOF_N_NEIGHBORS}, LOF > {LOF_THRESHOLD})...")
    res_lof = executar_lof_por_orgao(
        df_feat,
        n_neighbors=LOF_N_NEIGHBORS,
        lof_threshold=LOF_THRESHOLD,
    )

    df_feat["iso_score"] = res_iso["iso_score"]
    df_feat["iso_sinalizado"] = res_iso["iso_sinalizado"]
    df_feat["lof_score"] = res_lof["lof_score"]
    df_feat["lof_sinalizado"] = res_lof["lof_sinalizado"].fillna(False)
    df_feat["ambos_iso_lof"] = df_feat["iso_sinalizado"] & df_feat["lof_sinalizado"]
    df_feat["qualquer_sinalizado"] = df_feat["iso_sinalizado"] | df_feat["lof_sinalizado"]

    # Métricas globais de concordância
    n_pos = int(len(df_feat))
    n_iso = int(df_feat["iso_sinalizado"].sum())
    n_lof = int(df_feat["lof_sinalizado"].sum())
    n_ambos = int(df_feat["ambos_iso_lof"].sum())
    n_uniao = int(df_feat["qualquer_sinalizado"].sum())
    jaccard = float(n_ambos / n_uniao) if n_uniao > 0 else 0.0
    n_orgaos_lof = int(df_feat.loc[df_feat["lof_score"].notna(), "orgao"].nunique())
    n_sem_lof = int(df_feat["lof_score"].isna().sum())

    # Checagem de estabilidade numérica do LOF (empates exatos em valores tabelados)
    lof_validos = df_feat["lof_score"].dropna()
    n_lof_extremo_empate = int((lof_validos > 1e6).sum())

    resumo = {
        "total_positivos": n_pos,
        "orgaos_totais": int(df_feat["orgao"].nunique()),
        "orgaos_avaliados_lof": n_orgaos_lof,
        "registros_sem_lof_orgao_pequeno": n_sem_lof,
        "iso_contamination": ISO_CONTAMINATION,
        "lof_n_neighbors": LOF_N_NEIGHBORS,
        "lof_threshold": LOF_THRESHOLD,
        "random_state": RANDOM_STATE,
        "qtd_iso": n_iso,
        "taxa_iso_pct": round(n_iso / n_pos * 100.0, 4),
        "qtd_lof": n_lof,
        "taxa_lof_pct": round(n_lof / n_pos * 100.0, 4),
        "apenas_iso": n_iso - n_ambos,
        "apenas_lof": n_lof - n_ambos,
        "ambos_iso_lof": n_ambos,
        "taxa_ambos_pct": round(n_ambos / n_pos * 100.0, 4),
        "uniao_iso_lof": n_uniao,
        "taxa_uniao_pct": round(n_uniao / n_pos * 100.0, 4),
        "indice_jaccard_iso_lof": round(jaccard, 4),
        "pct_iso_confirmado_por_lof": round((n_ambos / n_iso * 100.0) if n_iso else 0.0, 2),
        "lof_mediana": round(float(lof_validos.median()), 4),
        "lof_p95": round(float(lof_validos.quantile(0.95)), 4),
        "lof_p99": round(float(lof_validos.quantile(0.99)), 4),
        "qtd_lof_extremo_acima_1e6_empates": n_lof_extremo_empate,
    }

    with open(OUTPUTS_TABLES_DIR / "etapa2_resumo_modelos.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    # 4. Tabelas analíticas
    print("4/5 Salvando tabelas analíticas e executando análise de sensibilidade paramétrica...")
    cols_export = [
        "ano",
        "data_empenho",
        "orgao",
        "numero_empenho",
        "nome_credor",
        "cnpj_cpf",
        "classe_credor",
        "elemento_despesa_descricao",
        "valor_pago",
        "log10_valor_pago",
        "freq_credor_orgao",
        "razao_concentracao_orgao",
        "iso_score",
        "iso_sinalizado",
        "lof_score",
        "lof_sinalizado",
        "ambos_iso_lof",
    ]
    df_sinalizados = df_feat.loc[df_feat["qualquer_sinalizado"], cols_export].sort_values(
        ["ambos_iso_lof", "iso_score"], ascending=[False, False]
    )
    df_sinalizados.to_csv(
        OUTPUTS_TABLES_DIR / "etapa2_sinalizacoes_iso_lof.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Resumo por ano
    df_anual = (
        df_feat.groupby("ano", as_index=False)
        .agg(
            qtd_pagamentos=("valor_pago", "count"),
            qtd_iso=("iso_sinalizado", "sum"),
            qtd_lof=("lof_sinalizado", "sum"),
            qtd_ambos_iso_lof=("ambos_iso_lof", "sum"),
            soma_valor_ambos=("valor_pago", lambda s: s[df_feat.loc[s.index, "ambos_iso_lof"]].sum()),
        )
    )
    df_anual["taxa_iso_pct"] = (df_anual["qtd_iso"] / df_anual["qtd_pagamentos"] * 100.0).round(3)
    df_anual["taxa_lof_pct"] = (df_anual["qtd_lof"] / df_anual["qtd_pagamentos"] * 100.0).round(3)
    df_anual["taxa_ambos_pct"] = (df_anual["qtd_ambos_iso_lof"] / df_anual["qtd_pagamentos"] * 100.0).round(3)
    df_anual.to_csv(
        OUTPUTS_TABLES_DIR / "etapa2_sinalizacoes_por_ano.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Resumo por órgão (cruzando com Benford MAD da Etapa 1)
    df_orgaos = (
        df_feat.groupby("orgao", as_index=False)
        .agg(
            qtd_pagamentos=("valor_pago", "count"),
            qtd_iso=("iso_sinalizado", "sum"),
            qtd_lof=("lof_sinalizado", "sum"),
            qtd_ambos_iso_lof=("ambos_iso_lof", "sum"),
            soma_valor_pago=("valor_pago", "sum"),
        )
    )
    df_orgaos["taxa_iso_pct"] = (df_orgaos["qtd_iso"] / df_orgaos["qtd_pagamentos"] * 100.0).round(2)
    df_orgaos["taxa_lof_pct"] = (df_orgaos["qtd_lof"] / df_orgaos["qtd_pagamentos"] * 100.0).round(2)
    df_orgaos["taxa_ambos_pct"] = (df_orgaos["qtd_ambos_iso_lof"] / df_orgaos["qtd_pagamentos"] * 100.0).round(2)

    benford_org_path = OUTPUTS_TABLES_DIR / "benford_d1_por_orgao.csv"
    if benford_org_path.exists():
        df_benf_org = pd.read_csv(benford_org_path)[["orgao", "mad", "classificacao_mad"]]
        df_orgaos = df_orgaos.merge(df_benf_org, on="orgao", how="left")

    df_orgaos = df_orgaos.sort_values(["qtd_ambos_iso_lof", "taxa_ambos_pct"], ascending=False).reset_index(drop=True)
    df_orgaos.to_csv(
        OUTPUTS_TABLES_DIR / "etapa2_sinalizacoes_por_orgao.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Top elementos de despesa entre os registros em concordância (ISO ∩ LOF)
    sub_ambos = df_feat[df_feat["ambos_iso_lof"]]
    df_elem_ambos = (
        sub_ambos.assign(elemento_despesa_descricao=sub_ambos["elemento_despesa_descricao"].fillna("Não Informado"))
        .groupby("elemento_despesa_descricao", as_index=False)
        .agg(
            qtd_consenso=("valor_pago", "count"),
            soma_valor_pago=("valor_pago", "sum"),
            mediana_valor_pago=("valor_pago", "median"),
        )
        .sort_values("qtd_consenso", ascending=False)
        .reset_index(drop=True)
    )
    df_elem_ambos["pct_no_consenso"] = (df_elem_ambos["qtd_consenso"] / max(len(sub_ambos), 1) * 100.0).round(2)
    df_elem_ambos.head(20).to_csv(
        OUTPUTS_TABLES_DIR / "etapa2_sinalizacoes_por_elemento.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Análise de sensibilidade paramétrica (Objetivo Específico 5)
    sens_rows = []
    for cont in [0.005, 0.01, 0.02]:
        iso_tmp = (
            res_iso
            if cont == ISO_CONTAMINATION
            else executar_isolation_forest(df_feat, contamination=cont, random_state=RANDOM_STATE)
        )
        for lof_thr in [1.5, 2.0]:
            flag_iso = iso_tmp["iso_sinalizado"]
            flag_lof = (df_feat["lof_score"] > lof_thr).fillna(False)
            n_i = int(flag_iso.sum())
            n_l = int(flag_lof.sum())
            n_a = int((flag_iso & flag_lof).sum())
            n_u = int((flag_iso | flag_lof).sum())
            sens_rows.append(
                {
                    "iso_contamination": cont,
                    "lof_n_neighbors": LOF_N_NEIGHBORS,
                    "lof_threshold": lof_thr,
                    "qtd_iso": n_i,
                    "qtd_lof": n_l,
                    "qtd_ambos_iso_lof": n_a,
                    "pct_iso_confirmado_lof": round((n_a / n_i * 100.0) if n_i else 0.0, 2),
                    "jaccard": round((n_a / n_u) if n_u else 0.0, 4),
                    "configuracao_principal": (cont == ISO_CONTAMINATION and lof_thr == LOF_THRESHOLD),
                }
            )
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(
        OUTPUTS_TABLES_DIR / "etapa2_sensibilidade_parametrica.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 5. Figuras UFAC 300 dpi
    print("5/5 Gerando figuras UFAC (300 dpi)...")
    plotar_dispersao_iso_lof(df_feat, OUTPUTS_FIGURES_DIR / "etapa2_dispersao_iso_lof_log10.png")
    plotar_concordancia_e_anual(resumo, df_anual, OUTPUTS_FIGURES_DIR / "etapa2_concordancia_e_evolucao_anual.png")
    plotar_top_orgaos_consenso(df_orgaos, OUTPUTS_FIGURES_DIR / "etapa2_top15_orgaos_sinalizacoes.png", top_n=15)

    print("\n=== RESUMO ETAPA 2 — ISO + LOF ===")
    print(json.dumps(resumo, indent=2, ensure_ascii=False))
    print("\n=== SENSIBILIDADE PARAMÉTRICA ===")
    print(df_sens.to_string(index=False))
    print("\n=== TOP 10 ÓRGÃOS POR CONCORDÂNCIA (ISO ∩ LOF) ===")
    print(
        df_orgaos[["orgao", "qtd_pagamentos", "qtd_iso", "qtd_lof", "qtd_ambos_iso_lof", "taxa_ambos_pct", "mad"]]
        .head(10)
        .to_string(index=False)
    )
    print("\n=== TOP 10 ELEMENTOS NO CONSENSO (ISO ∩ LOF) ===")
    print(df_elem_ambos[["elemento_despesa_descricao", "qtd_consenso", "pct_no_consenso", "mediana_valor_pago"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
