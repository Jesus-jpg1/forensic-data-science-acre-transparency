"""Módulo de ingestão, higienização e auditoria dos microdados de despesas (2020–2025).

Regras de negócio obrigatórias (validadas na EDA):
- Leitura de CSVs quadrimestrais em data/{ano}/*.csv (sep=';', utf-8 com fallback latin1, on_bad_lines='skip').
- Chave composta única: (ano, orgao, numero_empenho).
- Conversão monetária de strings "R$ x.xxx,xx" para float.
- Conversão de data_empenho (DD/MM/AAAA) para datetime.
- CPFs mascarados (6 dígitos, LGPD): NUNCA preencher com zeros à esquerda;
  agrupar credores sempre por ['nome_credor', 'cnpj_cpf'].
- Filtro estrito valor_pago > 0 para Benford, escala log10 e modelos de valor.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ANOS,
    COLUNA_DATA,
    COLUNAS_CHAVE_CREDOR,
    COLUNAS_CHAVE_UNICA,
    COLUNAS_MONETARIAS,
    DATA_DIR,
)


def _ler_csv_com_fallback(caminho: Path) -> pd.DataFrame:
    """Lê CSV delimitado por ';' tentando UTF-8 e usando Latin-1 como fallback."""
    try:
        return pd.read_csv(
            caminho,
            sep=";",
            encoding="utf-8",
            low_memory=False,
            on_bad_lines="skip",
        )
    except UnicodeDecodeError:
        return pd.read_csv(
            caminho,
            sep=";",
            encoding="latin1",
            low_memory=False,
            on_bad_lines="skip",
        )


def carregar_dados_brutos(
    data_dir: Path = DATA_DIR,
    anos: Iterable[int] = ANOS,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega e concatena todos os CSVs quadrimestrais com auditoria de linhas."""
    lista_dfs = []
    auditoria = []

    for ano in anos:
        pasta_ano = Path(data_dir) / str(ano)
        if not pasta_ano.exists():
            continue

        arquivos_csv = sorted(pasta_ano.glob("*.csv"))
        for arquivo in arquivos_csv:
            with open(arquivo, "r", encoding="utf-8", errors="ignore") as f:
                linhas_fisicas = max(sum(1 for _ in f) - 1, 0)

            df_temp = _ler_csv_com_fallback(arquivo)
            linhas_carregadas = len(df_temp)

            auditoria.append(
                {
                    "ano": ano,
                    "arquivo": arquivo.name,
                    "linhas_fisicas": linhas_fisicas,
                    "linhas_carregadas": linhas_carregadas,
                    "diferenca_descartada": linhas_fisicas - linhas_carregadas,
                }
            )
            lista_dfs.append(df_temp)

    if not lista_dfs:
        raise FileNotFoundError(
            f"Nenhum arquivo CSV encontrado em {data_dir} para os anos {list(anos)}."
        )

    df_bruto = pd.concat(lista_dfs, ignore_index=True)
    df_auditoria = pd.DataFrame(auditoria)
    return df_bruto, df_auditoria


def converter_valor_monetario(serie: pd.Series) -> pd.Series:
    """Converte strings no formato 'R$ 1.234,56' para float preservando NaN."""
    if pd.api.types.is_numeric_dtype(serie):
        return serie.astype(float)

    limpa = (
        serie.astype("string")
        .str.replace("R$", "", regex=False)
        .str.strip()
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(limpa, errors="coerce")


def higienizar_dados(df_bruto: pd.DataFrame) -> pd.DataFrame:
    """Aplica as conversões e regras de higienização validadas na EDA."""
    df = df_bruto.copy()

    # 1. Conversão das colunas monetárias
    for col in COLUNAS_MONETARIAS:
        if col in df.columns:
            df[col] = converter_valor_monetario(df[col])

    # 2. Conversão da data de empenho (DD/MM/AAAA)
    if COLUNA_DATA in df.columns:
        df[COLUNA_DATA] = pd.to_datetime(
            df[COLUNA_DATA], format="%d/%m/%Y", errors="coerce"
        )

    # 3. Normalização de texto básico em colunas-chave (sem alterar dígitos do CPF mascarado)
    for col in ["orgao", "nome_credor", "classe_credor", "elemento_despesa_descricao"]:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    if "cnpj_cpf" in df.columns:
        # Remove espaços e eventual pontuação SEM preencher zeros à esquerda (regra LGPD)
        df["cnpj_cpf"] = (
            df["cnpj_cpf"]
            .astype("string")
            .str.strip()
            .str.replace(r"\D", "", regex=True)
        )

    return df


def filtrar_pagamentos_positivos(df: pd.DataFrame) -> pd.DataFrame:
    """Retorna apenas transações com valor_pago estritamente positivo (> 0)."""
    return df[df["valor_pago"].notna() & (df["valor_pago"] > 0)].copy()


def criar_chave_credor(df: pd.DataFrame) -> pd.Series:
    """Constrói identificador composto ['nome_credor', 'cnpj_cpf'] evitando colisões de CPF mascarado."""
    nome = df[COLUNAS_CHAVE_CREDOR[0]].fillna("NAO_INFORMADO").astype(str).str.strip()
    doc = df[COLUNAS_CHAVE_CREDOR[1]].fillna("SEM_DOC").astype(str).str.strip()
    return nome + " | " + doc


def auditar_base(df: pd.DataFrame) -> dict:
    """Calcula métricas de integridade para conferência com a EDA validada."""
    vp = df["valor_pago"]
    vp_pos = vp[vp.notna() & (vp > 0)]
    tam_doc = {
        int(k): int(v)
        for k, v in df["cnpj_cpf"].dropna().str.len().value_counts().items()
    }

    return {
        "total_registros": int(len(df)),
        "total_colunas": int(df.shape[1]),
        "duplicadas_exatas": int(df.duplicated().sum()),
        "chaves_unicas_empenho": int(df.groupby(COLUNAS_CHAVE_UNICA).ngroups),
        "orgaos_unicos": int(df["orgao"].nunique()),
        "credores_unicos_nome": int(df["nome_credor"].nunique()),
        "credores_unicos_composto": int(criar_chave_credor(df).nunique()),
        "datas_invalidas": int(df[COLUNA_DATA].isna().sum()),
        "data_min": str(df[COLUNA_DATA].min().date()) if df[COLUNA_DATA].notna().any() else None,
        "data_max": str(df[COLUNA_DATA].max().date()) if df[COLUNA_DATA].notna().any() else None,
        "valor_pago_nulos": int(vp.isna().sum()),
        "valor_pago_zerados": int((vp == 0).sum()),
        "valor_pago_negativos": int((vp < 0).sum()),
        "valor_pago_positivos": int(len(vp_pos)),
        "soma_valor_pago": float(vp_pos.sum()),
        "mediana_valor_pago_positivo": float(vp_pos.median()),
        "media_valor_pago_positivo": float(vp_pos.mean()),
        "tamanhos_cnpj_cpf": tam_doc,
    }


def carregar_base_limpa(
    data_dir: Path = DATA_DIR,
    anos: Iterable[int] = ANOS,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Atalho para carregar e higienizar toda a base local de 2020–2025."""
    df_bruto, df_auditoria = carregar_dados_brutos(data_dir=data_dir, anos=anos)
    df_limpo = higienizar_dados(df_bruto)
    return df_limpo, df_auditoria
