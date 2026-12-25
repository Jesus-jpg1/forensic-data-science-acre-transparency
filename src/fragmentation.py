"""Etapa 6 (Complementar) — Análise de Fragmentação Temporal e Potencial Fracionamento de Despesas.

Nota epistemológica obrigatória:
    Padrões de múltiplos empenhos no mesmo mês ou abaixo de tetos de dispensa
    constituem exclusivamente SINALIZAÇÕES para análise contextual (podendo
    decorrer de medições contratuais, Atas de Registro de Preços ou faturamento
    por unidade). Nenhuma métrica deste módulo afirma fracionamento ilícito ou fraude.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.ingestion import criar_chave_credor

# Tetos de referência para dispensa por valor (compras e serviços em geral)
# 2020: Lei 8.666/93 (Decreto 9.412/2018); 2021-2025: Lei 14.133/2021 art. 75, II (atualizações anuais)
TETOS_DISPENSA_POR_ANO: dict[int, float] = {
    2020: 17600.00,
    2021: 50000.00,
    2022: 54020.41,
    2023: 57208.33,
    2024: 59906.02,
    2025: 62725.59,
}

CLASSES_EXCLUIDAS_CONTRATACAO = {
    "FOLHA DE PAGAMENTO",
    "ENCARGOS SOCIAIS",
    "TRIBUTOS FEDERAIS",
    "ESTAGIARIO",
    "AJUDA FINANCEIRA",
    "AÇAO JUDICIAL",
    "ACAO JUDICIAL",
    "RESSARCIMENTO",
    "INDENIZAÇOES",
}

ELEMENTOS_EXCLUIDOS_CONTRATACAO = {
    "Vencimentos e Vantagens Fixas - Pessoal Civil",
    "Vencimentos e Vantagens Fixas - Pessoal Militar",
    "Obrigacoes Patronais",
    "Aposentadorias, Reserva Remunerada e Reformas",
    "Pensoes do RPPS e do Militar",
    "Diarias - Civil",
    "Diarias - Militar",
    "Auxilio-Alimentacao",
    "Auxilio-Transporte",
    "Auxilio Financeiro a Estudantes",
    "Outros Auxilios Financeiros a Pessoas Fisicas",
    "Sentencas Judiciais",
    "Contratacao por Tempo Determinado",
}


def filtrar_universo_contratacoes_pj(df_positivos: pd.DataFrame) -> pd.DataFrame:
    """Seleciona pagamentos positivos a Pessoas Jurídicas (CNPJ 14 dígitos) em despesas de contratação."""
    df = df_positivos.copy()
    mask_cnpj = df["cnpj_cpf"].astype(str).str.len() == 14
    mask_fopag = ~df["nome_credor"].fillna("").astype(str).str.upper().str.contains("FOPAG")
    mask_classe = ~df["classe_credor"].fillna("").astype(str).str.upper().isin(CLASSES_EXCLUIDAS_CONTRATACAO)
    mask_elem = ~df["elemento_despesa_descricao"].fillna("").astype(str).isin(ELEMENTOS_EXCLUIDOS_CONTRATACAO)

    sub = df[mask_cnpj & mask_fopag & mask_classe & mask_elem].copy()
    sub["credor_chave"] = criar_chave_credor(sub)
    sub["ano_mes"] = sub["data_empenho"].dt.to_period("M").astype(str)
    sub["teto_dispensa_ano"] = sub["ano"].map(TETOS_DISPENSA_POR_ANO).astype(float)

    hist_up = sub["historico"].fillna("").astype(str).str.upper()
    sub["cita_licitacao_ou_contrato"] = hist_up.str.contains(
        r"PREG[ÃA]O|CONCORR[ÊE]NCIA|TOMADA DE PRE|CONTRATO|ATA DE REGISTRO|ATA N|SRP|ADES[ÃA]O",
        regex=True,
    )
    sub["cita_dispensa_ou_inexig"] = hist_up.str.contains(
        r"DISPENSA|INEXIGIBILIDADE|EMERG[ÊE]NCIA",
        regex=True,
    )
    return sub


def detectar_fragmentacao_mensal(
    df_pj: pd.DataFrame,
    min_empenhos_mes: int = 5,
) -> pd.DataFrame:
    """Identifica combinações (ano_mes, orgao, credor_chave, elemento) com alta fragmentação mensal."""
    # Conta empenhos no mesmo dia para medir concentração intra-diária
    por_dia = (
        df_pj.groupby(["ano_mes", "orgao", "credor_chave", "elemento_despesa_descricao", "data_empenho"])
        .size()
        .reset_index(name="empenhos_no_dia")
    )
    max_dia = (
        por_dia.groupby(["ano_mes", "orgao", "credor_chave", "elemento_despesa_descricao"], as_index=False)
        ["empenhos_no_dia"]
        .max()
        .rename(columns={"empenhos_no_dia": "max_empenhos_mesmo_dia"})
    )

    grp = (
        df_pj.groupby(
            ["ano", "ano_mes", "orgao", "credor_chave", "nome_credor", "cnpj_cpf", "elemento_despesa_descricao"],
            as_index=False,
        )
        .agg(
            qtd_empenhos_mes=("valor_pago", "count"),
            dias_distintos=("data_empenho", "nunique"),
            soma_valor_mes=("valor_pago", "sum"),
            mediana_valor=("valor_pago", "median"),
            max_valor=("valor_pago", "max"),
            pct_cita_licitacao=("cita_licitacao_ou_contrato", lambda s: round(float(s.mean()) * 100.0, 1)),
            pct_cita_dispensa=("cita_dispensa_ou_inexig", lambda s: round(float(s.mean()) * 100.0, 1)),
        )
    )
    grp = grp.merge(
        max_dia,
        on=["ano_mes", "orgao", "credor_chave", "elemento_despesa_descricao"],
        how="left",
    )
    sinalizados = grp[grp["qtd_empenhos_mes"] >= min_empenhos_mes].sort_values(
        ["qtd_empenhos_mes", "soma_valor_mes"], ascending=[False, False]
    )
    return sinalizados.reset_index(drop=True)


def detectar_potencial_fracionamento_teto(
    df_pj: pd.DataFrame,
    min_empenhos_ano: int = 3,
    fator_soma_minimo: float = 1.5,
) -> pd.DataFrame:
    """Sinaliza grupos anuais (ano, orgao, credor, elemento) com todos os empenhos abaixo do teto legal,
    mas cuja soma anual excede o teto em pelo menos `fator_soma_minimo` vezes.
    """
    grp = (
        df_pj.groupby(
            ["ano", "teto_dispensa_ano", "orgao", "credor_chave", "nome_credor", "cnpj_cpf", "elemento_despesa_descricao"],
            as_index=False,
        )
        .agg(
            qtd_empenhos_ano=("valor_pago", "count"),
            meses_ativos=("ano_mes", "nunique"),
            soma_valor_ano=("valor_pago", "sum"),
            mediana_valor=("valor_pago", "median"),
            max_valor=("valor_pago", "max"),
            pct_cita_licitacao=("cita_licitacao_ou_contrato", lambda s: round(float(s.mean()) * 100.0, 1)),
            pct_cita_dispensa=("cita_dispensa_ou_inexig", lambda s: round(float(s.mean()) * 100.0, 1)),
        )
    )
    grp["razao_soma_sobre_teto"] = (grp["soma_valor_ano"] / grp["teto_dispensa_ano"]).round(2)

    mask = (
        (grp["qtd_empenhos_ano"] >= min_empenhos_ano)
        & (grp["max_valor"] < grp["teto_dispensa_ano"])
        & (grp["soma_valor_ano"] >= grp["teto_dispensa_ano"] * fator_soma_minimo)
    )
    sinalizados = grp[mask].sort_values(
        ["soma_valor_ano", "qtd_empenhos_ano"], ascending=[False, False]
    )
    return sinalizados.reset_index(drop=True)
