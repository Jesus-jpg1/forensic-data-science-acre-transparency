# CONTEXTO_TCC.md — Guia Mestre para Execução no VS Code (Google Antigravity)

## 1. Visão Geral e Objetivo do TCC
- **Título:** Ciência de Dados Aplicada na Detecção de Anomalias em Portais de Transparência: Um Estudo de Caso do Governo do Estado do Acre
- **Autor / Instituição:** Guilherme de Jesus Carvalho — Bacharelado em Sistemas de Informação (UFAC)
- **Orientação:** Prof.ª Dra. Laura Costa Sarkis (Orientadora) | Prof.ª Dra. Lorena Yanet Cáceres Tomaya (Coorientadora)
- **Escopo:** Microdados abertos de despesas públicas do Poder Executivo do Estado do Acre (Portal da Transparência / SICAF), recorte temporal **2020–2025**.
- **Problema de Pesquisa:** A publicação bruta de centenas de milhares de registros gera *"opacidade por excesso"* (*information overload*), inviabilizando a triagem manual pela sociedade civil, academia e jornalistas. Além disso, a base não possui rótulos prévios (*unlabelled data*) e contém despesas normativas tabeladas que geram falsos positivos em análises puramente numéricas.
- **Pergunta de Pesquisa:** *"Em que medida a aplicação de um pipeline de Ciência de Dados baseado em Aprendizado Não Supervisionado (Isolation Forest, Local Outlier Factor e DBSCAN), testes de aderência à Lei de Benford e análise por Z-Score, combinados ao Processamento de Linguagem Natural, permite sinalizar e caracterizar padrões atípicos nos arquivos de despesas do Portal da Transparência do Estado do Acre (2020–2025), sem dados previamente rotulados?"*
- **Hipótese / Premissa:** A maioria dos registros representa transações normais; contudo, a combinação de triagem estatística, aprendizado não supervisionado, mineração de texto e grafos permite isolar atipicidades contextuais e reduzir falsos positivos normativos.
- **Objetivo Geral:** Desenvolver e avaliar um pipeline metodológico baseado no ciclo KDD em Python para detectar, priorizar e caracterizar padrões anômalos nas despesas públicas do Acre (2020–2025).

---

## 2. Base Teórica e Fontes de Referência
- **Marcos Legais:** Lei de Responsabilidade Fiscal (LC nº 101/2000) e Lei de Acesso à Informação (Lei nº 12.527/2011) — fundamentam a transparência ativa e a disponibilidade dos microdados.
- **Metodologia KDD:** Fayyad et al. (1996) e Goldschmidt & Passos (2005) — estruturam o fluxo de análise integral (100% dos registros disponíveis, sem amostragem).
- **Lei de Newcomb-Benford e Estatística:**
  - *Cavalcanti (2014)*: Aplicação da Lei de Benford (1º e 2º dígitos), Qui-Quadrado ($\chi^2$), Z-Score e MAD em gastos públicos (CPGF); estabelece que desvios não provam culpa, servindo como critério de priorização.
  - *Pereira (2025)*: KDD + Benford + Qui-Quadrado + Z-Score em despesas públicas (Goiás/2024); fundamenta a remoção de zeros antes da extração do 1º dígito.
- **Aprendizado Não Supervisionado e Redes:**
  - *Nunes et al. (2021)* (IEEE Access): Detecção de anomalias em compras públicas sem rótulos e modelagem por redes complexas.
  - *Schiavon (2019)*: Uso de Local Outlier Factor (LOF) em Python (`pandas`, `numpy`, `scikit-learn`) sobre gastos públicos (SICONFI) com contextualização.
  - *Referências Algorítmicas:* Liu, Ting & Zhou (2008) para **Isolation Forest**; Breunig et al. (2000) para **LOF**; Ester et al. (1996) para **DBSCAN**; Aggarwal & Sathe (2017) para *Outlier Ensembles*.

---

## 3. Dados, Regras de Negócio e Pipeline Técnico

### 3.1. Estrutura e Volumetria Validada (2020–2025)
- **Origem:** Arquivos CSV quadrimestrais em `data/{ano}/*.csv` (separador `;`, `encoding='utf-8'` com fallback `latin1`, `on_bad_lines='skip'`).
- **Dimensão:** **429.986 transações** válidas (99,98% de aproveitamento), **18 colunas**, **104 órgãos consolidados** (119 grafias brutas na origem antes da padronização ortográfica), **49.934 credores únicos** (por nome), **R$ 53,67 bilhões** em `valor_pago` (R$ 54,68 bi empenhado; R$ 53,95 bi liquidado).
- **18 Colunas:**
  - *Chave/Tempo:* `ano`, `data_empenho`, `numero_empenho`
  - *Envolvidos:* `orgao`, `nome_credor`, `cnpj_cpf`, `classe_credor`
  - *Orçamentárias:* `elemento_despesa`, `elemento_despesa_descricao`, `fonte`, `funcao`, `funcao_descricao`, `subfuncao`, `subfuncao_descricao`
  - *Textual:* `historico`
  - *Financeiras:* `valor_empenho`, `valor_liquidado`, `valor_pago`

### 3.2. Regras de Negócio e Higienização Obrigatórias
1. **Chave Composta Única:** `(ano, orgao, numero_empenho)` identifica univocamente todos os 429.986 registros (0% de linhas duplicadas).
2. **Conversões:** Valores monetários vêm como string `"R$ x.xxx,xx"` (converter para `float`). `data_empenho` vem como `DD/MM/AAAA` (0 datas inválidas entre `2020-01-17` e `2025-12-31`).
3. **CPFs Mascarados (LGPD):** `cnpj_cpf` contém **212.347 CPFs com 6 dígitos** e **217.639 CNPJs com 14 dígitos**. **NUNCA preencher CPFs com zeros à esquerda.** Para evitar colisões ao agrupar credores, usar sempre a chave composta `['nome_credor', 'cnpj_cpf']`.
4. **Zeros, Nulos e Negativos:** Há `0` valores negativos e `0` registros com `valor_pago > valor_empenho`. Existem `5` nulos e `29.971` zerados em `valor_pago` (`24.193` com empenho zerado e `5.778` empenhados e não pagos). Para Benford, escala logarítmica e modelos de valor, filtrar estritamente **`valor_pago > 0` (400.010 registros)**.
5. **Assimetria Extrema:** Nos registros positivos, a mediana é **R$ 2.250,00** e a média é **R$ 134.161,56** (cauda longa). Exige transformação `log10` e modelos não paramétricos.
6. **Padronização Ortográfica de Órgãos:** 13 grupos de variações puramente tipográficas de exportação (quebra de linha por hífen, espaços deslocados/múltiplos e pontuação residual — `FUNTAC`, `FUNDESEG`, `PMAC`, `Representação em Brasília`, `SEPLAN`, `SEE`, `SEJUSP`, `SEDUR`, `SEET`, `SEINFRA`, `SEPLAG`, `SEPA` e `CDSA`) são unificados via dicionário determinístico auditável em `src/ingestion.py` (`MAPA_NORMALIZACAO_ORGAOS`), reduzindo de **119 grafias brutas** para **104 órgãos consolidados** e mantendo **100% de unicidade** da chave composta `(ano, orgao, numero_empenho)` (429.986 chaves únicas).

### 3.3. Pipeline KDD Planejado (Python 3.10+)
- **Stack:** `pandas`, `numpy`, `scipy.stats`, `statsmodels`, `scikit-learn`, `networkx`, `pyvis`, `matplotlib`, `seaborn`.
- **Etapa 1 — Triagem Estatística (Benford):** Extração do 1º dígito significativo (`D1`) em três recortes complementares — **global (2020–2025)**, **anual (2020 a 2025)** e **por órgão consolidado (`n >= 100`)** — combinando teste Qui-Quadrado, `Z-Score` por dígito (limiar crítico `|Z| > 2.57` para 99% de confiança) e **MAD** (classificação de Nigrini, 2012).
- **Etapa 2 — Aprendizado Não Supervisionado:**
  - *Isolation Forest (ISO):* Sobre atributos quantitativos (valor, frequência e razão de concentração), `contamination=0.01`, `random_state=42`.
  - *Local Outlier Factor (LOF):* Executado por órgão, `n_neighbors=20`, variáveis padronizadas, sinalização para `LOF > 1.5`.
- **Etapa 3 — NLP no Campo `historico`:** Vetorização **TF-IDF + DBSCAN** (mediana de 31 palavras/236 caracteres) para agrupar despesas normativas/contratos e isolar falsos positivos tabelados (ex.: diárias e auxílios).
- **Etapa 4 — Redes Complexas:** Grafos bipartidos (`orgao <-> credor`) via `networkx` para mapear recorrência e concentração de fornecedores.
- **Etapa 5 — Escore de Prioridade e Análise Contextual:** Consolidação de concordância entre métodos por registro e classificação qualitativa em: *(a) explicado por regra/contexto*, *(b) atipicidade sem explicação encontrada* ou *(c) inconclusivo*.

---

## 4. Estado Atual vs. Próximos Passos

### Já Concluído
- Projeto de TCC estruturado (`ProjetoTCC_GuilhermeDeJesusCarvalho FINAL.pdf`) e template `abnTeX2` (`Projeto/main.tex`) no repositório.
- Testes piloto iniciais em Colab (`tccForensicDataScienceAcrePortal.ipynb` e `2.ipynb`), identificando desvios normativos nos dígitos 4 e 7 (ex.: Diárias e Fundo Penitenciário) e recorrência multiórgão.
- **EDA Completa Validada** (`tccForensicDataScienceAcrePortal3(EDA).ipynb` e `apresentacao EDA TCC.pdf`): carga integral de 2020–2025, auditoria de chaves/CPFs/datas/textos, diagnóstico financeiro e visualizações em escala logarítmica.

### Próximos Passos (VS Code + Cronograma 2026.2/2027)
1. **Arquitetura Local:** Organizar o repositório em módulos `.py` reutilizáveis (ingestão/limpeza, Benford, ISO/LOF, NLP/DBSCAN, Grafos, Escore) e notebooks `.ipynb` limpos executando sobre os dados locais (sem dependência de Google Drive/Colab).
2. **Experimentos Computacionais (Fev–Mar/2027):** Rodar o pipeline completo sobre os 400.010 pagamentos positivos (2020–2025), calcular concordância entre modelos e validar sensibilidade paramétrica.
3. **Visualizações e Escrita (Mar/2027):** Gerar figuras finais em alta resolução (paleta institucional UFAC `#004AAD` e `#FBB714`; corrigir ticks logarítmicos para iniciar em `R$ 1`, evitando `R$ 0` espúrio) e redigir Capítulos 1–5 no `Projeto/main.tex` (Defesa prevista: `05/04/2027`; Entrega final: `05/05/2027`).

---

## 5. Diretrizes de Atuação para o Google Antigravity
1. **Postura Epistemológica Obrigatória:** Tratar saídas algorítmicas estritamente como *"sinalizações"*, *"atipicidades"* ou *"candidatos a anomalia"*. **Nunca** afirmar fraude, corrupção ou ilegalidade nos códigos, comentários ou textos gerados.
2. **Fidelidade às Regras de Dados:** Respeitar integralmente as descobertas da EDA (manter CPFs com 6 dígitos; agrupar PF por `['nome_credor', 'cnpj_cpf']`; filtrar `valor_pago > 0` para Benford/log; usar `random_state=42`).
3. **Ambiente Local e Reprodutibilidade:** Escrever código limpo para execução local no VS Code usando caminhos relativos à raiz do repositório (`data/`, `src/`, `notebooks/`, `outputs/`), eliminando chamadas de `google.colab` ou `drive.mount`.
4. **Rigor Científico:** Não inventar métricas, citações, resultados ou hiperparâmetros não documentados. Antes de alterar regras metodológicas definidas na Seção 3, confirmar explicitamente o impacto no texto do TCC.
