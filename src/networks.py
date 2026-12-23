"""Etapa 4 — Redes Complexas (Grafos Bipartidos Órgão <-> Credor).

Referência: Nunes et al. (2021).
Regra obrigatória:
    Nós de credores utilizam a chave composta ['nome_credor', 'cnpj_cpf'] para
    evitar colisões entre CPFs mascarados de 6 dígitos (LGPD).
"""

from __future__ import annotations

import networkx as nx
import pandas as pd

from src.ingestion import criar_chave_credor


def construir_grafo_bipartido(df_positivos: pd.DataFrame) -> nx.Graph:
    """Constrói grafo bipartido ponderado conectando órgãos e credores."""
    df = df_positivos.copy()
    df["credor_chave"] = criar_chave_credor(df)

    arestas = (
        df.groupby(["orgao", "credor_chave"], as_index=False)
        .agg(
            qtd_transacoes=("valor_pago", "count"),
            valor_total=("valor_pago", "sum"),
        )
    )

    G = nx.Graph()
    for row in arestas.itertuples(index=False):
        no_orgao = f"ORGAO::{row.orgao}"
        no_credor = f"CREDOR::{row.credor_chave}"
        G.add_node(no_orgao, bipartite="orgao", label=row.orgao)
        G.add_node(no_credor, bipartite="credor", label=row.credor_chave)
        G.add_edge(
            no_orgao,
            no_credor,
            qtd_transacoes=int(row.qtd_transacoes),
            valor_total=float(row.valor_total),
        )
    return G


def resumir_recorrencia_credores(df_positivos: pd.DataFrame) -> pd.DataFrame:
    """Resume recorrência multiórgão e volume financeiro por credor composto."""
    df = df_positivos.copy()
    df["credor_chave"] = criar_chave_credor(df)

    resumo = (
        df.groupby("credor_chave", as_index=False)
        .agg(
            qtd_orgaos=("orgao", "nunique"),
            qtd_transacoes=("valor_pago", "count"),
            valor_total=("valor_pago", "sum"),
        )
        .sort_values(["qtd_orgaos", "valor_total"], ascending=[False, False])
        .reset_index(drop=True)
    )
    return resumo
