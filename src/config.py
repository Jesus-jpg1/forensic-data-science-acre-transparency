"""Configurações centrais, caminhos relativos e hiperparâmetros do pipeline KDD."""

from pathlib import Path

# Caminhos relativos à raiz do repositório
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
NOTEBOOKS_DIR = ROOT_DIR / "Notebooks"
OUTPUTS_DIR = ROOT_DIR / "outputs"
OUTPUTS_FIGURES_DIR = OUTPUTS_DIR / "figures"
OUTPUTS_TABLES_DIR = OUTPUTS_DIR / "tables"
OUTPUTS_GRAPHS_DIR = OUTPUTS_DIR / "graphs"
PROJETO_DIR = ROOT_DIR / "Projeto"

# Recorte temporal validado na EDA
ANOS = [2020, 2021, 2022, 2023, 2024, 2025]

# Reprodutibilidade
RANDOM_STATE = 42

# Definições de colunas (18 atributos originais)
COLUNAS_CHAVE_UNICA = ["ano", "orgao", "numero_empenho"]
COLUNAS_CHAVE_CREDOR = ["nome_credor", "cnpj_cpf"]
COLUNAS_MONETARIAS = ["valor_empenho", "valor_liquidado", "valor_pago"]
COLUNA_DATA = "data_empenho"
COLUNA_TEXTO = "historico"

# Hiperparâmetros do pipeline (Seção 3.3 do CONTEXTO_TCC.md)
BENFORD_MIN_N_ORGAO = 100
BENFORD_Z_CRITICO = 2.57  # 99% de confiança

ISO_CONTAMINATION = 0.01
LOF_N_NEIGHBORS = 20
LOF_THRESHOLD = 1.5

# Paleta institucional UFAC e cores auxiliares para gráficos
COR_UFAC_AZUL = "#004AAD"
COR_UFAC_AMARELO = "#FBB714"
COR_DESTAQUE_ALERTA = "#D92D20"
COR_NEUTRA = "#4A5568"
