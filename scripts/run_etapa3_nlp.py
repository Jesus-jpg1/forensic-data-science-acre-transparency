"""Execução reprodutível da Etapa 3 — NLP no campo 'historico' (TF-IDF + DBSCAN).

Aplica vetorização TF-IDF (unigramas e bigramas, remoção de dígitos e stopwords
administrativas) e clusterização DBSCAN (métrica cosseno, eps=0.45, min_samples=10)
sobre os 41.081 candidatos sinalizados na Etapa 2 (ISO ∪ LOF), com análise de
sensibilidade em eps ∈ {0.35, 0.45, 0.50}.

Nota epistemológica:
    Agrupamentos densos (cluster >= 0) caracterizam padrões textuais recorrentes
    (frequentemente despesas normativas/contratuais); rótulo -1 (ruído textual)
    indica descrições isoladas para priorização de análise contextual.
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
from sklearn.cluster import DBSCAN

from src.config import (
    COLUNAS_CHAVE_UNICA,
    COR_DESTAQUE_ALERTA,
    COR_UFAC_AMARELO,
    COR_UFAC_AZUL,
    OUTPUTS_FIGURES_DIR,
    OUTPUTS_TABLES_DIR,
)
from src.ingestion import carregar_base_limpa
from src.nlp_clustering import agrupar_historicos_dbscan, extrair_termos_por_cluster
from src.visualization import configurar_estilo_ufac

EPS_PRINCIPAL = 0.45
MIN_SAMPLES_PRINCIPAL = 10


def fmt_int(n: int | float) -> str:
    return f"{int(round(n)):,}".replace(",", ".")


def plotar_funil_reducao(resumo: dict, destino: Path) -> None:
    """Plota o funil de triagem KDD: 400.010 -> 41.081 -> 420 -> 50."""
    configurar_estilo_ufac()
    etapas = [
        "Pagamentos Positivos\n(valor_pago > 0)",
        "Sinalizados Etapa 2\n(ISO ∪ LOF)",
        "Ruído Textual DBSCAN\n(dentro de ISO ∪ LOF)",
        "Concordância Numérica\n(ISO ∩ LOF)",
        "Alta Prioridade Tripla\n(ISO ∩ LOF ∩ Ruído NLP)",
    ]
    valores = [
        resumo["total_positivos_base"],
        resumo["total_candidatos_etapa2"],
        resumo["qtd_ruido_textual_total"],
        resumo["total_consenso_iso_lof"],
        resumo["qtd_tripla_iso_lof_ruido"],
    ]
    cores = ["#718096", COR_UFAC_AZUL, COR_UFAC_AMARELO, "#DD6B20", COR_DESTAQUE_ALERTA]

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    y_pos = np.arange(len(etapas))[::-1]
    bars = ax.barh(y_pos, valores, color=cores, alpha=0.92, edgecolor="#1A202C", linewidth=0.6)
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(etapas, fontsize=9.8, fontweight="bold")
    ax.set_xlim(10, max(valores) * 5.0)
    ax.set_xlabel("Quantidade de Registros (Escala Logarítmica)", fontweight="bold")
    ax.set_title(
        "Funil de Triagem KDD — Redução do Universo Analítico (Etapas 0 a 3)",
        fontsize=12.0,
        fontweight="bold",
        pad=10,
    )
    for bar, v in zip(bars, valores):
        pct = (v / resumo["total_positivos_base"]) * 100.0
        ax.text(
            v * 1.18,
            bar.get_y() + bar.get_height() / 2,
            f"{fmt_int(v)} ({pct:.3f}%)" if pct < 0.1 else f"{fmt_int(v)} ({pct:.2f}%)".replace(".", ","),
            va="center",
            fontsize=9.2,
            fontweight="bold",
        )
    plt.tight_layout()
    fig.savefig(destino, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plotar_top_clusters_e_contextualizacao(
    df_clusters: pd.DataFrame,
    resumo: dict,
    destino: Path,
) -> None:
    """Plota Top 12 clusters densos do DBSCAN e quebra do consenso ISO ∩ LOF (agrupado vs ruído)."""
    configurar_estilo_ufac()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.8), gridspec_kw={"width_ratios": [1.45, 1.0]})

    top12 = df_clusters[df_clusters["dbscan_cluster"] >= 0].head(12).iloc[::-1]
    labels = [
        f"C{int(c)}: {t[:34]}..." if len(t) > 37 else f"C{int(c)}: {t}"
        for c, t in zip(top12["dbscan_cluster"], top12["principais_termos_tfidf"])
    ]
    bars = ax1.barh(labels, top12["qtd_registros"], color=COR_UFAC_AZUL, alpha=0.9)
    ax1.set_xlim(0, top12["qtd_registros"].max() * 1.22)
    ax1.set_xlabel("Quantidade de Registros Agrupados", fontweight="bold")
    ax1.set_title("Top 12 Clusters Textuais Densos (TF-IDF + DBSCAN)", fontsize=11.3, fontweight="bold")
    for b, q in zip(bars, top12["qtd_registros"]):
        ax1.text(
            q + top12["qtd_registros"].max() * 0.015,
            b.get_y() + b.get_height() / 2,
            fmt_int(q),
            va="center",
            fontsize=8.6,
            fontweight="bold",
        )

    cats = ["Agrupado em Cluster\nTextual Denso (>= 0)", "Ruído Textual\nIsolado (Cluster = -1)"]
    vals = [resumo["qtd_consenso_em_cluster_denso"], resumo["qtd_tripla_iso_lof_ruido"]]
    cores = [COR_UFAC_AMARELO, COR_DESTAQUE_ALERTA]
    b2 = ax2.bar(cats, vals, color=cores, alpha=0.92, edgecolor="#1A202C", linewidth=0.7, width=0.55)
    ax2.set_ylim(0, max(vals) * 1.24)
    ax2.set_ylabel("Registros no Consenso ISO ∩ LOF (n = 420)", fontweight="bold")
    ax2.set_title("Triagem Textual sobre o Consenso ISO ∩ LOF", fontsize=11.3, fontweight="bold")
    for bar, v in zip(b2, vals):
        pct = v / max(resumo["total_consenso_iso_lof"], 1) * 100.0
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(vals) * 0.025,
            f"{fmt_int(v)}\n({pct:.1f}%)".replace(".", ","),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(destino, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Carregando base limpa e unindo campo 'historico' aos 41.081 candidatos da Etapa 2...")
    df_limpo, _ = carregar_base_limpa()
    df_sin = pd.read_csv(OUTPUTS_TABLES_DIR / "etapa2_sinalizacoes_iso_lof.csv")
    df_sin = df_sin.merge(
        df_limpo[COLUNAS_CHAVE_UNICA + ["historico"]],
        on=COLUNAS_CHAVE_UNICA,
        how="left",
    )
    assert df_sin["historico"].notna().all(), "Encontrados históricos nulos após merge pela chave única!"

    print(f"2/4 Executando TF-IDF + DBSCAN (eps={EPS_PRINCIPAL}, min_samples={MIN_SAMPLES_PRINCIPAL}, cosine)...")
    labels, vectorizer, matriz_tfidf = agrupar_historicos_dbscan(
        df_sin["historico"],
        max_features=3000,
        eps=EPS_PRINCIPAL,
        min_samples=MIN_SAMPLES_PRINCIPAL,
        metric="cosine",
    )
    termos_cluster = extrair_termos_por_cluster(matriz_tfidf, labels, vectorizer, top_n=6)

    df_sin["dbscan_cluster"] = labels.to_numpy()
    df_sin["nlp_ruido_textual"] = df_sin["dbscan_cluster"] == -1
    df_sin["principais_termos_cluster"] = df_sin["dbscan_cluster"].map(termos_cluster)
    df_sin["tripla_iso_lof_nlp"] = df_sin["ambos_iso_lof"] & df_sin["nlp_ruido_textual"]

    # 3. Sensibilidade em eps ∈ {0.35, 0.45, 0.50}
    print("3/4 Calculando sensibilidade paramétrica do DBSCAN (eps = 0.35, 0.45, 0.50)...")
    sens_rows = []
    for eps in [0.35, 0.45, 0.50]:
        if eps == EPS_PRINCIPAL:
            lbl = labels.to_numpy()
        else:
            lbl = DBSCAN(eps=eps, min_samples=MIN_SAMPLES_PRINCIPAL, metric="cosine", n_jobs=-1).fit_predict(matriz_tfidf)
        n_clust = len(set(lbl)) - (1 if -1 in lbl else 0)
        n_ruido = int((lbl == -1).sum())
        n_tripla = int(((lbl == -1) & df_sin["ambos_iso_lof"].to_numpy()).sum())
        sens_rows.append(
            {
                "eps": eps,
                "min_samples": MIN_SAMPLES_PRINCIPAL,
                "qtd_clusters_densos": n_clust,
                "qtd_ruido_textual": n_ruido,
                "pct_ruido_textual": round(n_ruido / len(lbl) * 100.0, 2),
                "qtd_iso_lof_em_ruido": n_tripla,
                "pct_iso_lof_em_ruido": round(n_tripla / max(int(df_sin["ambos_iso_lof"].sum()), 1) * 100.0, 2),
                "configuracao_principal": eps == EPS_PRINCIPAL,
            }
        )
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(
        OUTPUTS_TABLES_DIR / "etapa3_sensibilidade_dbscan.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 4. Tabelas de resumo e exportação
    print("4/4 Salvando tabelas e figuras UFAC da Etapa 3...")
    df_clusters = (
        df_sin.groupby("dbscan_cluster", as_index=False)
        .agg(
            qtd_registros=("valor_pago", "count"),
            qtd_consenso_iso_lof=("ambos_iso_lof", "sum"),
            soma_valor_pago=("valor_pago", "sum"),
            mediana_valor_pago=("valor_pago", "median"),
            elemento_predominante=("elemento_despesa_descricao", lambda s: s.mode().iloc[0] if not s.mode().empty else "N/A"),
        )
        .sort_values("qtd_registros", ascending=False)
        .reset_index(drop=True)
    )
    df_clusters["principais_termos_tfidf"] = df_clusters["dbscan_cluster"].map(termos_cluster)
    df_clusters["pct_dos_candidatos"] = (df_clusters["qtd_registros"] / len(df_sin) * 100.0).round(2)
    df_clusters.to_csv(
        OUTPUTS_TABLES_DIR / "etapa3_clusters_dbscan_resumo.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Salvar tabela enriquecida de todos os 41.081 candidatos com cluster DBSCAN (para Etapa 5)
    cols_enriq = [
        "ano", "data_empenho", "orgao", "numero_empenho", "nome_credor", "cnpj_cpf",
        "classe_credor", "elemento_despesa_descricao", "valor_pago", "iso_score",
        "iso_sinalizado", "lof_score", "lof_sinalizado", "ambos_iso_lof",
        "dbscan_cluster", "nlp_ruido_textual", "tripla_iso_lof_nlp", "principais_termos_cluster",
    ]
    df_sin[cols_enriq].to_csv(
        OUTPUTS_TABLES_DIR / "etapa3_candidatos_com_nlp.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Salvar os registros de alta prioridade tripla (ISO ∩ LOF ∩ Ruído NLP) com o texto do historico
    df_tripla = df_sin[df_sin["tripla_iso_lof_nlp"]].sort_values("valor_pago", ascending=False)
    df_tripla[cols_enriq + ["historico"]].to_csv(
        OUTPUTS_TABLES_DIR / "etapa3_alta_prioridade_tripla.csv",
        index=False,
        encoding="utf-8-sig",
    )

    n_consenso = int(df_sin["ambos_iso_lof"].sum())
    n_tripla = int(df_sin["tripla_iso_lof_nlp"].sum())
    n_ruido = int(df_sin["nlp_ruido_textual"].sum())
    n_clusters = int((df_clusters["dbscan_cluster"] >= 0).sum())

    resumo = {
        "total_positivos_base": 400010,
        "total_candidatos_etapa2": int(len(df_sin)),
        "eps": EPS_PRINCIPAL,
        "min_samples": MIN_SAMPLES_PRINCIPAL,
        "metric": "cosine",
        "tfidf_vocabulario": int(matriz_tfidf.shape[1]),
        "qtd_clusters_densos": n_clusters,
        "qtd_agrupados_em_clusters": int(len(df_sin) - n_ruido),
        "pct_agrupados_em_clusters": round((len(df_sin) - n_ruido) / len(df_sin) * 100.0, 2),
        "qtd_ruido_textual_total": n_ruido,
        "pct_ruido_textual_total": round(n_ruido / len(df_sin) * 100.0, 2),
        "total_consenso_iso_lof": n_consenso,
        "qtd_consenso_em_cluster_denso": n_consenso - n_tripla,
        "pct_consenso_em_cluster_denso": round((n_consenso - n_tripla) / max(n_consenso, 1) * 100.0, 2),
        "qtd_tripla_iso_lof_ruido": n_tripla,
        "pct_tripla_sobre_consenso": round(n_tripla / max(n_consenso, 1) * 100.0, 2),
        "pct_tripla_sobre_base_positiva": round(n_tripla / 400010 * 100.0, 4),
    }
    with open(OUTPUTS_TABLES_DIR / "etapa3_resumo_nlp.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    plotar_funil_reducao(resumo, OUTPUTS_FIGURES_DIR / "etapa3_funil_reducao_kdd.png")
    plotar_top_clusters_e_contextualizacao(
        df_clusters,
        resumo,
        OUTPUTS_FIGURES_DIR / "etapa3_clusters_dbscan_e_consenso.png",
    )

    print("\n=== RESUMO ETAPA 3 — NLP (TF-IDF + DBSCAN) ===")
    print(json.dumps(resumo, indent=2, ensure_ascii=False))
    print("\n=== SENSIBILIDADE DBSCAN ===")
    print(df_sens.to_string(index=False))
    print("\n=== TOP 10 CLUSTERS DENSOS ===")
    print(
        df_clusters[df_clusters["dbscan_cluster"] >= 0][
            ["dbscan_cluster", "qtd_registros", "qtd_consenso_iso_lof", "elemento_predominante", "principais_termos_tfidf"]
        ]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
