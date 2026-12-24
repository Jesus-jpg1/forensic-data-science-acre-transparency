"""Execução reprodutível da Etapa 5 — Escore de Prioridade e Análise Contextual Qualitativa.

Consolida todas as 5 dimensões independentes do pipeline KDD sobre os 41.081
candidatos da Etapa 2 (e resumo sobre os 400.010 pagamentos positivos):
1. Benford (Etapa 1): órgão em Não Conformidade (MAD > 0,015);
2. Isolation Forest (Etapa 2): sinalização global (contamination=0,01);
3. Local Outlier Factor (Etapa 2): sinalização local por órgão (LOF > 1,5);
4. NLP TF-IDF + DBSCAN (Etapa 3): descrição textual isolada (cluster == -1);
5. Redes Complexas (Etapa 4): credor com alta recorrência multiórgão (>= 10 órgãos).

Aplica a taxonomia qualitativa da Seção 3.3 do CONTEXTO_TCC.md aos 50 registros
da Alta Prioridade Tripla (ISO ∩ LOF ∩ Ruído NLP):
  (a) explicado por regra/contexto
  (b) atipicidade sem explicação encontrada
  (c) inconclusivo

Nota epistemológica obrigatória:
    Nenhuma classificação neste módulo afirma fraude, corrupção ou ilegalidade.
"""

from __future__ import annotations

import json
import re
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
from src.scoring import CATEGORIAS_ANALISE_CONTEXTUAL, calcular_escore_concordancia
from src.visualization import configurar_estilo_ufac


def fmt_int(n: int | float) -> str:
    return f"{int(round(n)):,}".replace(",", ".")


def classificar_contexto_qualitativo(row: pd.Series) -> tuple[str, str]:
    """Classifica cada registro de alta prioridade na taxonomia qualitativa oficial do TCC.

    Critérios objetivos e auditáveis sobre os microdados abertos (sem afirmar irregularidade):
    - (a) explicado por regra/contexto:
          Folha de pagamento / ajustes contábeis / rescisão / encargos / tributos PGFN,
          transferência intraorçamentária prevista em lei, financiamento BNDES, acordo
          judicial com nº de processo, ou licitação/convênio federal com instrumento
          contratual/edital explicitado no histórico.
    - (b) atipicidade sem explicação encontrada:
          Contraste forte entre valor elevado e ausência de modalidade licitatória
          ordinária ou justificativa detalhada nos microdados (ex.: inexigibilidade,
          dispensa emergencial de alto valor ou múltiplos repasses milionários via
          termo de colaboração para eventos), demandando verificação em documentos externos.
    - (c) inconclusivo:
          Histórico truncado ou contendo apenas referência parcial a medição/processo SEI
          sem especificar modalidade licitatória/contrato, impedindo conclusão apenas
          pelos microdados publicados no portal.
    """
    hist = str(row.get("historico", "")).upper()
    classe = str(row.get("classe_credor", "")).upper()
    elem = str(row.get("elemento_despesa_descricao", "")).upper()
    credor = str(row.get("nome_credor", "")).upper()

    # 1. Folha de pagamento, ajustes contábeis, rescisões, auxílios e tributos/encargos
    if (
        "FOPAG" in credor
        or classe in {"FOLHA DE PAGAMENTO", "ESTAGIARIO", "AJUDA FINANCEIRA", "TRIBUTOS FEDERAIS"}
        or any(k in hist for k in ["FOLHA DE PAGAMENTO", "FOLHA COMLEMENTAR", "RESCIS", "PGFN", "PARCELAMENTO DA LEI"])
    ):
        return (
            CATEGORIAS_ANALISE_CONTEXTUAL[0],
            "Rotina de folha/rescisão/ajuste contábil ou parcelamento tributário (atipicidade de cauda inferior ou texto individualizado).",
        )

    # 2. Transferência intraorçamentária legal, financiamento BNDES ou acordo judicial com processo
    if any(k in hist for k in ["BNDES", "LEI Nº 4.338", "PROCESSO JUDI", "ACORDO EXTRAJUDICIAL"]):
        return (
            CATEGORIAS_ANALISE_CONTEXTUAL[0],
            "Operação com base legal/judicial ou financiamento público explícito no histórico (BNDES, lei estadual ou processo judicial).",
        )

    # 3. Dispensas emergenciais, inexigibilidade ou termos de colaboração milionários para eventos
    if any(k in hist for k in ["INEXIGIBILIDADE", "DISPENSA DE LICITA", "SITUAÇÃO DE EMERGÊNCIA", "TERMO DE COLABORAÇÃO"]):
        return (
            CATEGORIAS_ANALISE_CONTEXTUAL[1],
            "Alto valor sob dispensa emergencial, inexigibilidade ou termo de colaboração para eventos; requer exame de processo/parecer externo.",
        )

    # 4. Histórico truncado (termina em vírgula) ou medição/contratação sem citação de edital/licitação/contrato
    tem_licitacao_ou_contrato = any(
        k in hist
        for k in [
            "PREGÃO", "PREGAO", "CONCORRÊNCIA", "CONCORRENCIA", "TOMADA DE PREÇO",
            "TOMADA DE PRECOS", "CONTRATO", "CONVÊNIO", "CONVENIO", "CON- NIO", "SUDAM", "CONCURSO PÚBLICO",
        ]
    )
    if hist.strip().endswith(",") or not tem_licitacao_ou_contrato:
        return (
            CATEGORIAS_ANALISE_CONTEXTUAL[2],
            "Histórico truncado ou sem indicação explícita de contrato/modalidade licitatória nos microdados abertos.",
        )

    # 5. Contratação com licitação/convênio/contrato explícito no histórico
    return (
        CATEGORIAS_ANALISE_CONTEXTUAL[0],
        "Contratação/obra/aquisição de grande porte com instrumento licitatório, contrato ou convênio federal explicitado no histórico.",
    )


def atribuir_faixa_prioridade(qtd: int) -> str:
    if qtd >= 4:
        return "Crítica (4–5 sinais)"
    if qtd == 3:
        return "Alta (3 sinais)"
    if qtd == 2:
        return "Moderada (2 sinais)"
    return "Baixa (1 sinal)"


def plotar_escore_e_qualitativo(
    df_cand: pd.DataFrame,
    df_tripla: pd.DataFrame,
    destino: Path,
) -> None:
    """Plota distribuição do escore de concordância (41.081 candidatos) e taxonomia qualitativa (50 casos)."""
    configurar_estilo_ufac()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    ordem_faixas = [
        "Baixa (1 sinal)",
        "Moderada (2 sinais)",
        "Alta (3 sinais)",
        "Crítica (4–5 sinais)",
    ]
    cont_f = df_cand["faixa_prioridade"].value_counts().reindex(ordem_faixas, fill_value=0)
    cores_f = [COR_UFAC_AZUL, "#3182CE", COR_UFAC_AMARELO, COR_DESTAQUE_ALERTA]

    bars1 = ax1.bar(ordem_faixas, cont_f.values, color=cores_f, alpha=0.92, edgecolor="#1A202C", linewidth=0.6)
    ax1.set_yscale("log")
    ax1.set_ylim(1, max(cont_f.values) * 4.5)
    ax1.set_ylabel("Quantidade de Candidatos (Escala Log)", fontweight="bold")
    ax1.set_title("Distribuição do Escore de Prioridade (n = 41.081)", fontsize=11.3, fontweight="bold")
    ax1.tick_params(axis="x", labelsize=8.8)
    for bar, v in zip(bars1, cont_f.values):
        pct = v / len(df_cand) * 100.0
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            v * 1.22,
            f"{fmt_int(v)}\n({pct:.2f}%)".replace(".", ","),
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
        )

    cont_q = df_tripla["classificacao_contextual"].value_counts().reindex(
        list(CATEGORIAS_ANALISE_CONTEXTUAL), fill_value=0
    )
    labels_q = [
        "Explicado por\nregra/contexto",
        "Atipicidade sem\nexplicação encontrada",
        "Inconclusivo\n(dados parciais)",
    ]
    cores_q = [COR_UFAC_AZUL, COR_DESTAQUE_ALERTA, COR_UFAC_AMARELO]
    bars2 = ax2.bar(labels_q, cont_q.values, color=cores_q, alpha=0.92, edgecolor="#1A202C", linewidth=0.7, width=0.58)
    ax2.set_ylim(0, max(cont_q.values) * 1.24)
    ax2.set_ylabel("Registros na Alta Prioridade Tripla (n = 50)", fontweight="bold")
    ax2.set_title("Análise Contextual Qualitativa (ISO ∩ LOF ∩ Ruído NLP)", fontsize=11.3, fontweight="bold")
    for bar, v in zip(bars2, cont_q.values):
        pct = v / max(len(df_tripla), 1) * 100.0
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(cont_q.values) * 0.025,
            f"{int(v)}\n({pct:.1f}%)".replace(".", ","),
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(destino, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1/3 Carregando saídas das Etapas 1, 2, 3 e 4 para consolidação do Escore de Prioridade...")
    df_cand = pd.read_csv(OUTPUTS_TABLES_DIR / "etapa3_candidatos_com_nlp.csv")
    df_benf_org = pd.read_csv(OUTPUTS_TABLES_DIR / "benford_d1_por_orgao.csv")
    df_rede_cred = pd.read_csv(OUTPUTS_TABLES_DIR / "etapa4_recorrencia_credores.csv")
    df_tripla = pd.read_csv(OUTPUTS_TABLES_DIR / "etapa3_alta_prioridade_tripla.csv")

    # Sinal 1 (Etapa 1): órgão em Não conformidade no Benford (MAD > 0.015)
    orgaos_benf_nc = set(
        df_benf_org.loc[df_benf_org["mad"] > 0.015, "orgao"].astype(str)
    )
    df_cand["flag_benford_orgao"] = df_cand["orgao"].astype(str).isin(orgaos_benf_nc)

    # Sinal 5 (Etapa 4): credor com alta recorrência multiórgão (>= 10 órgãos)
    df_cand["credor_chave"] = (
        df_cand["nome_credor"].fillna("NAO_INFORMADO").astype(str).str.strip()
        + " | "
        + df_cand["cnpj_cpf"].fillna("SEM_DOC").astype(str).str.strip()
    )
    mapa_qtd_org = dict(zip(df_rede_cred["credor_chave"], df_rede_cred["qtd_orgaos"]))
    mapa_flag_rede = dict(zip(df_rede_cred["credor_chave"], df_rede_cred["flag_rede_multiorgao"]))
    df_cand["qtd_orgaos_credor"] = df_cand["credor_chave"].map(mapa_qtd_org).fillna(1).astype(int)
    df_cand["flag_rede_multiorgao"] = df_cand["credor_chave"].map(mapa_flag_rede).fillna(False).astype(bool)

    colunas_flag = [
        "flag_benford_orgao",
        "iso_sinalizado",
        "lof_sinalizado",
        "nlp_ruido_textual",
        "flag_rede_multiorgao",
    ]
    df_cand = calcular_escore_concordancia(df_cand, colunas_flag)
    df_cand["faixa_prioridade"] = df_cand["qtd_metodos_sinalizados"].apply(atribuir_faixa_prioridade)

    df_cand = df_cand.sort_values(
        ["qtd_metodos_sinalizados", "tripla_iso_lof_nlp", "valor_pago"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    df_cand.to_csv(
        OUTPUTS_TABLES_DIR / "etapa5_escore_prioridade_candidatos.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Top 100 por escore de prioridade para inspeção rápida
    df_cand.head(100).to_csv(
        OUTPUTS_TABLES_DIR / "etapa5_top100_prioridade.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 2. Análise Contextual Qualitativa nos 50 registros da Alta Prioridade Tripla (ISO ∩ LOF ∩ Ruído NLP)
    print("2/3 Aplicando taxonomia qualitativa oficial aos 50 casos da Alta Prioridade Tripla...")
    df_tripla["flag_benford_orgao"] = df_tripla["orgao"].astype(str).isin(orgaos_benf_nc)
    df_tripla["credor_chave"] = (
        df_tripla["nome_credor"].fillna("NAO_INFORMADO").astype(str).str.strip()
        + " | "
        + df_tripla["cnpj_cpf"].fillna("SEM_DOC").astype(str).str.strip()
    )
    df_tripla["qtd_orgaos_credor"] = df_tripla["credor_chave"].map(mapa_qtd_org).fillna(1).astype(int)
    df_tripla["flag_rede_multiorgao"] = df_tripla["credor_chave"].map(mapa_flag_rede).fillna(False).astype(bool)
    df_tripla = calcular_escore_concordancia(df_tripla, colunas_flag)
    df_tripla["faixa_prioridade"] = df_tripla["qtd_metodos_sinalizados"].apply(atribuir_faixa_prioridade)

    classificacoes = df_tripla.apply(classificar_contexto_qualitativo, axis=1)
    df_tripla["classificacao_contextual"] = [c[0] for c in classificacoes]
    df_tripla["justificativa_contextual"] = [c[1] for c in classificacoes]
    df_tripla = df_tripla.sort_values(
        ["qtd_metodos_sinalizados", "valor_pago"], ascending=[False, False]
    ).reset_index(drop=True)

    df_tripla.to_csv(
        OUTPUTS_TABLES_DIR / "etapa5_analise_contextual_50_casos.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 3. Resumo final JSON + Figura UFAC
    print("3/3 Gerando resumo consolidado e figura final da Etapa 5...")
    dist_faixas = df_cand["faixa_prioridade"].value_counts().to_dict()
    dist_sinais = {int(k): int(v) for k, v in df_cand["qtd_metodos_sinalizados"].value_counts().sort_index().items()}
    dist_qual = df_tripla["classificacao_contextual"].value_counts().to_dict()

    resumo = {
        "total_positivos_base": 400010,
        "total_candidatos_avaliados": int(len(df_cand)),
        "dimensoes_escore": colunas_flag,
        "distribuicao_qtd_sinais": dist_sinais,
        "distribuicao_faixas_prioridade": dist_faixas,
        "qtd_prioridade_critica_4_5": int((df_cand["qtd_metodos_sinalizados"] >= 4).sum()),
        "qtd_5_sinais_maximo": int((df_cand["qtd_metodos_sinalizados"] == 5).sum()),
        "total_casos_analise_contextual": int(len(df_tripla)),
        "distribuicao_taxonomia_qualitativa": dist_qual,
    }
    with open(OUTPUTS_TABLES_DIR / "etapa5_resumo_final.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    plotar_escore_e_qualitativo(
        df_cand,
        df_tripla,
        OUTPUTS_FIGURES_DIR / "etapa5_escore_prioridade_e_qualitativo.png",
    )

    print("\n=== RESUMO FINAL — ETAPA 5 (ESCORE DE PRIORIDADE + ANÁLISE CONTEXTUAL) ===")
    print(json.dumps(resumo, indent=2, ensure_ascii=False))
    print("\n=== DISTRIBUIÇÃO QUALITATIVA DOS 50 CASOS (ISO ∩ LOF ∩ RUÍDO NLP) ===")
    print(df_tripla["classificacao_contextual"].value_counts().to_string())
    print("\n=== CASOS CLASSIFICADOS COMO 'atipicidade sem explicação encontrada' OU 'inconclusivo' ===")
    sub_atencao = df_tripla[df_tripla["classificacao_contextual"] != CATEGORIAS_ANALISE_CONTEXTUAL[0]]
    print(
        sub_atencao[[
            "ano", "orgao", "nome_credor", "valor_pago", "qtd_metodos_sinalizados", "classificacao_contextual"
        ]].to_string(index=False)
    )


if __name__ == "__main__":
    main()
