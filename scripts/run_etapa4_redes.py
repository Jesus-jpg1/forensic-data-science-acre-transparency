"""Execução reprodutível da Etapa 4 — Redes Complexas (Grafo Bipartido Órgão <-> Credor).

Referência: Nunes et al. (2021).
Regras obrigatórias:
- Base de pagamentos positivos (valor_pago > 0, 400.010 registros) com 104 órgãos consolidados.
- Nós de credores utilizam a chave composta ['nome_credor', 'cnpj_cpf'] (preservando CPFs de 6 dígitos).
- Gera métricas em outputs/tables/, figuras UFAC em outputs/figures/ e grafo interativo PyVis em outputs/graphs/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from pyvis.network import Network

from src.config import (
    COR_DESTAQUE_ALERTA,
    COR_UFAC_AMARELO,
    COR_UFAC_AZUL,
    OUTPUTS_FIGURES_DIR,
    OUTPUTS_GRAPHS_DIR,
    OUTPUTS_TABLES_DIR,
    RANDOM_STATE,
)
from src.ingestion import carregar_base_limpa, criar_chave_credor, filtrar_pagamentos_positivos
from src.networks import construir_grafo_bipartido
from src.visualization import configurar_estilo_ufac

LIMIAR_MULTIORGAO = 10


def fmt_int(n: int | float) -> str:
    return f"{int(round(n)):,}".replace(",", ".")


def fmt_reais_curto(v: float) -> str:
    if abs(v) >= 1e9:
        return f"R$ {v / 1e9:.2f} bi".replace(".", ",")
    if abs(v) >= 1e6:
        return f"R$ {v / 1e6:.2f} mi".replace(".", ",")
    return f"R$ {v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def plotar_distribuicao_graus_e_top_credores(
    df_cred: pd.DataFrame,
    destino: Path,
) -> None:
    """Plota distribuição de graus (órgãos por credor) e Top 15 credores multiórgão."""
    configurar_estilo_ufac()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), gridspec_kw={"width_ratios": [1.0, 1.35]})

    cont_graus = df_cred["qtd_orgaos"].value_counts().sort_index()
    ax1.bar(cont_graus.index, cont_graus.values, color=COR_UFAC_AZUL, alpha=0.88, width=0.8)
    ax1.set_yscale("log")
    ax1.axvline(
        LIMIAR_MULTIORGAO,
        color=COR_DESTAQUE_ALERTA,
        linestyle="--",
        linewidth=1.8,
        label=f"Limiar alta recorrência (>= {LIMIAR_MULTIORGAO} órgãos)",
    )
    ax1.set_xlabel("Quantidade de Órgãos Atendidos pelo Credor (Grau)", fontweight="bold")
    ax1.set_ylabel("Quantidade de Credores (Escala Log)", fontweight="bold")
    ax1.set_title("Distribuição de Grau dos Credores na Rede Bipartida", fontsize=11.2, fontweight="bold")
    ax1.legend(frameon=True, loc="upper right")

    top15 = df_cred.head(15).iloc[::-1]
    labels = [
        f"{n[:34]}..." if len(n) > 37 else n
        for n in top15["nome_credor"].fillna("N/A")
    ]
    bars = ax2.barh(labels, top15["qtd_orgaos"], color=COR_UFAC_AZUL, alpha=0.9)
    xmax = max(top15["qtd_orgaos"].max(), 1)
    ax2.set_xlim(0, xmax * 1.24)
    ax2.set_xlabel("Número de Órgãos Distintos Atendidos", fontweight="bold")
    ax2.set_title("Top 15 Credores por Recorrência Multiórgão (2020–2025)", fontsize=11.2, fontweight="bold")
    for bar, q, val in zip(bars, top15["qtd_orgaos"], top15["valor_total"]):
        ax2.text(
            q + xmax * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{int(q)} órgãos ({fmt_reais_curto(val)})",
            va="center",
            fontsize=8.2,
            fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(destino, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plotar_grafo_estatico_nucleo(
    df_arestas: pd.DataFrame,
    destino: Path,
    top_credores: int = 12,
    top_arestas_por_credor: int = 4,
) -> None:
    """Plota subgrafo bipartido estático dos principais credores multiórgão e seus maiores fluxos."""
    configurar_estilo_ufac()
    top_c = (
        df_arestas.groupby("credor_chave")
        .agg(qtd_orgaos=("orgao", "nunique"), valor_total=("valor_total", "sum"))
        .sort_values(["qtd_orgaos", "valor_total"], ascending=[False, False])
        .head(top_credores)
        .index.tolist()
    )

    sub = (
        df_arestas[df_arestas["credor_chave"].isin(top_c)]
        .sort_values("valor_total", ascending=False)
        .groupby("credor_chave")
        .head(top_arestas_por_credor)
    )

    G_sub = nx.Graph()
    for row in sub.itertuples(index=False):
        nome_c = str(row.credor_chave).split(" | ")[0]
        label_c = nome_c[:24] + "..." if len(nome_c) > 27 else nome_c
        label_o = row.orgao.split("-")[-1].strip() if "-" in row.orgao else row.orgao[:18]
        G_sub.add_node(f"O::{row.orgao}", tipo="orgao", label=label_o)
        G_sub.add_node(f"C::{row.credor_chave}", tipo="credor", label=label_c)
        G_sub.add_edge(f"O::{row.orgao}", f"C::{row.credor_chave}", weight=np.log10(max(row.valor_total, 10.0)))

    fig, ax = plt.subplots(figsize=(13.5, 8.0))
    pos = nx.spring_layout(G_sub, k=0.95, seed=RANDOM_STATE, iterations=80)

    nos_o = [n for n, d in G_sub.nodes(data=True) if d["tipo"] == "orgao"]
    nos_c = [n for n, d in G_sub.nodes(data=True) if d["tipo"] == "credor"]

    widths = [max(0.6, (d["weight"] - 4.0) * 0.6) for _, _, d in G_sub.edges(data=True)]
    nx.draw_networkx_edges(G_sub, pos, alpha=0.35, width=widths, edge_color="#718096", ax=ax)
    nx.draw_networkx_nodes(
        G_sub, pos, nodelist=nos_o, node_color=COR_UFAC_AZUL, node_size=480,
        edgecolors="#1A202C", linewidths=0.8, label="Órgão Público", ax=ax
    )
    nx.draw_networkx_nodes(
        G_sub, pos, nodelist=nos_c, node_color=COR_UFAC_AMARELO, node_size=650,
        node_shape="s", edgecolors="#744210", linewidths=1.0, label="Credor Multiórgão (Top 12)", ax=ax
    )
    labels = {n: d["label"] for n, d in G_sub.nodes(data=True)}
    nx.draw_networkx_labels(G_sub, pos, labels=labels, font_size=7.4, font_weight="bold", ax=ax)

    ax.set_title(
        "Núcleo da Rede Bipartida Órgão ↔ Credor (Top 12 Credores Multiórgão e Principais Fluxos)",
        fontsize=12.0,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True, loc="upper left", markerscale=0.7)
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(destino, dpi=300, bbox_inches="tight")
    plt.close(fig)


def gerar_pyvis_interativo(
    df_arestas: pd.DataFrame,
    destino: Path,
    top_credores: int = 25,
    top_arestas_por_credor: int = 5,
) -> None:
    """Gera visualização interativa HTML (PyVis) dos principais credores multiórgão."""
    top_c = (
        df_arestas.groupby("credor_chave")
        .agg(qtd_orgaos=("orgao", "nunique"), valor_total=("valor_total", "sum"))
        .sort_values(["qtd_orgaos", "valor_total"], ascending=[False, False])
        .head(top_credores)
        .index.tolist()
    )
    sub = (
        df_arestas[df_arestas["credor_chave"].isin(top_c)]
        .sort_values("valor_total", ascending=False)
        .groupby("credor_chave")
        .head(top_arestas_por_credor)
    )

    net = Network(height="720px", width="100%", bgcolor="#FFFFFF", font_color="#1A202C")
    net.barnes_hut(gravity=-12000, central_gravity=0.35, spring_length=160)

    adicionados = set()
    for row in sub.itertuples(index=False):
        no_o = f"O::{row.orgao}"
        no_c = f"C::{row.credor_chave}"
        nome_c = str(row.credor_chave).split(" | ")[0]
        if no_o not in adicionados:
            sigla = row.orgao.split("-")[-1].strip() if "-" in row.orgao else row.orgao[:22]
            net.add_node(no_o, label=sigla, title=row.orgao, color=COR_UFAC_AZUL, size=18, shape="dot")
            adicionados.add(no_o)
        if no_c not in adicionados:
            net.add_node(
                no_c,
                label=nome_c[:26],
                title=f"{row.credor_chave}",
                color=COR_UFAC_AMARELO,
                size=22,
                shape="box",
            )
            adicionados.add(no_c)
        net.add_edge(
            no_o,
            no_c,
            value=float(np.log10(max(row.valor_total, 10.0))),
            title=f"Transações: {int(row.qtd_transacoes)} | Total: {fmt_reais_curto(row.valor_total)}",
        )

    net.write_html(str(destino))


def main() -> None:
    OUTPUTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Carregando pagamentos positivos (valor_pago > 0) e construindo grafo bipartido...")
    df_limpo, _ = carregar_base_limpa()
    df_pos = filtrar_pagamentos_positivos(df_limpo)
    df_pos["credor_chave"] = criar_chave_credor(df_pos)

    G = construir_grafo_bipartido(df_pos)
    nos_orgaos = [n for n, d in G.nodes(data=True) if d.get("bipartite") == "orgao"]
    nos_credores = [n for n, d in G.nodes(data=True) if d.get("bipartite") == "credor"]
    n_org = len(nos_orgaos)
    n_cred = len(nos_credores)
    n_arestas = G.number_of_edges()
    densidade_bip = n_arestas / (n_org * n_cred) if (n_org and n_cred) else 0.0

    print(f"Grafo bipartido: {n_org} órgãos | {n_cred:,} credores compostos | {n_arestas:,} arestas")

    print("2/4 Calculando métricas de recorrência multiórgão (credores) e concentração HHI (órgãos)...")
    df_arestas = (
        df_pos.groupby(["orgao", "credor_chave"], as_index=False)
        .agg(qtd_transacoes=("valor_pago", "count"), valor_total=("valor_pago", "sum"))
    )

    # Perfil por credor composto
    meta_credor = (
        df_pos.groupby("credor_chave", as_index=False)
        .agg(
            nome_credor=("nome_credor", "first"),
            cnpj_cpf=("cnpj_cpf", "first"),
            classe_credor=("classe_credor", lambda s: s.mode().iloc[0] if not s.mode().empty else "Não Informado"),
            qtd_orgaos=("orgao", "nunique"),
            qtd_transacoes=("valor_pago", "count"),
            valor_total=("valor_pago", "sum"),
        )
    )
    top_org_credor = (
        df_arestas.sort_values("valor_total", ascending=False)
        .drop_duplicates("credor_chave")
        .rename(columns={"orgao": "orgao_principal", "valor_total": "valor_orgao_principal"})
        [["credor_chave", "orgao_principal", "valor_orgao_principal"]]
    )
    df_cred = meta_credor.merge(top_org_credor, on="credor_chave", how="left")
    df_cred["concentracao_orgao_principal_pct"] = (
        df_cred["valor_orgao_principal"] / df_cred["valor_total"].replace(0, np.nan) * 100.0
    ).round(2)
    df_cred["flag_rede_multiorgao"] = df_cred["qtd_orgaos"] >= LIMIAR_MULTIORGAO
    df_cred = df_cred.sort_values(["qtd_orgaos", "valor_total"], ascending=[False, False]).reset_index(drop=True)
    df_cred.to_csv(
        OUTPUTS_TABLES_DIR / "etapa4_recorrencia_credores.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Perfil de concentração por órgão (HHI + participação do maior credor)
    org_rows = []
    for orgao, grp in df_arestas.groupby("orgao"):
        total = float(grp["valor_total"].sum())
        shares = grp["valor_total"].to_numpy() / total if total > 0 else np.zeros(len(grp))
        hhi = float(np.sum(shares ** 2))
        idx_max = grp["valor_total"].idxmax()
        maior_credor = str(grp.loc[idx_max, "credor_chave"]).split(" | ")[0]
        maior_pct = float(grp.loc[idx_max, "valor_total"] / total * 100.0) if total > 0 else 0.0
        org_rows.append(
            {
                "orgao": orgao,
                "qtd_credores_unicos": int(len(grp)),
                "qtd_transacoes": int(grp["qtd_transacoes"].sum()),
                "valor_total": total,
                "hhi_concentracao": round(hhi, 4),
                "maior_credor_nome": maior_credor,
                "maior_credor_pct": round(maior_pct, 2),
            }
        )
    df_org_rede = pd.DataFrame(org_rows).sort_values("hhi_concentracao", ascending=False).reset_index(drop=True)
    df_org_rede.to_csv(
        OUTPUTS_TABLES_DIR / "etapa4_centralidade_orgaos.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 3. Resumo JSON da Etapa 4
    n_multi2 = int((df_cred["qtd_orgaos"] >= 2).sum())
    n_multi10 = int((df_cred["qtd_orgaos"] >= LIMIAR_MULTIORGAO).sum())
    n_multi20 = int((df_cred["qtd_orgaos"] >= 20).sum())
    resumo = {
        "n_nos_orgaos": n_org,
        "n_nos_credores_compostos": n_cred,
        "n_arestas_orgao_credor": n_arestas,
        "densidade_bipartida": round(densidade_bip, 6),
        "grau_medio_orgao_credores": round(n_arestas / max(n_org, 1), 2),
        "grau_medio_credor_orgaos": round(n_arestas / max(n_cred, 1), 3),
        "max_orgaos_por_credor": int(df_cred["qtd_orgaos"].max()),
        "credor_maior_capilaridade": str(df_cred.iloc[0]["nome_credor"]),
        "qtd_credores_multiorgao_ge_2": n_multi2,
        "pct_credores_multiorgao_ge_2": round(n_multi2 / max(n_cred, 1) * 100.0, 2),
        "limiar_alta_recorrencia_orgaos": LIMIAR_MULTIORGAO,
        "qtd_credores_alta_recorrencia": n_multi10,
        "pct_credores_alta_recorrencia": round(n_multi10 / max(n_cred, 1) * 100.0, 2),
        "qtd_credores_ge_20_orgaos": n_multi20,
        "mediana_hhi_orgaos": round(float(df_org_rede["hhi_concentracao"].median()), 4),
    }
    with open(OUTPUTS_TABLES_DIR / "etapa4_resumo_redes.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    print("3/4 Gerando figuras estáticas UFAC (300 dpi) e grafo interativo PyVis...")
    plotar_distribuicao_graus_e_top_credores(
        df_cred,
        OUTPUTS_FIGURES_DIR / "etapa4_distribuicao_graus_e_multiorgao.png",
    )
    plotar_grafo_estatico_nucleo(
        df_arestas,
        OUTPUTS_FIGURES_DIR / "etapa4_grafo_bipartido_nucleo.png",
    )
    gerar_pyvis_interativo(
        df_arestas,
        OUTPUTS_GRAPHS_DIR / "etapa4_rede_bipartida_interativa.html",
    )

    print("4/4 Concluído!\n=== RESUMO ETAPA 4 — REDES COMPLEXAS ===")
    print(json.dumps(resumo, indent=2, ensure_ascii=False))
    print("\n=== TOP 10 CREDORES POR RECORRÊNCIA MULTIÓRGÃO ===")
    print(
        df_cred[["nome_credor", "classe_credor", "qtd_orgaos", "qtd_transacoes", "valor_total"]]
        .head(10)
        .to_string(index=False)
    )
    print("\n=== TOP 10 ÓRGÃOS COM MAIOR CONCENTRAÇÃO DE FORNECEDORES (HHI) ===")
    print(
        df_org_rede[["orgao", "qtd_credores_unicos", "hhi_concentracao", "maior_credor_nome", "maior_credor_pct"]]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
