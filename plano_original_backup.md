# Plano de Projeto: Assistente de Química Orgânica com Chemma-2B e LangGraph

## 1. Visão Geral e Objetivo Pedagógico

Este projeto consiste em uma ferramenta educacional 100% local voltada para aulas de **Química Orgânica** (ensino técnico e superior). O sistema permite que estudantes façam pedidos em linguagem natural (ex.: *"crie um derivado do ibuprofeno menos lipofílico"*) e recebam estruturas moleculares válidas, renderizadas em 2D, acompanhadas de uma explicação didática sobre as alterações estruturais e de propriedades.

Para unir a fluência de linguagem natural com precisão quimioinformática, o sistema utiliza uma arquitetura de **orquestrador + modelo especialista** gerenciada pelo **LangGraph**, com um ciclo automático de validação e autocorreção.

## 2. Stack Tecnológica

* **Linguagem e Gerenciamento de Ambiente:** Python 3.11+ gerenciado via **`uv`** (`pyproject.toml` + `uv.lock`)

* **Orquestração e Fluxo de Estados:** `langgraph` + `pydantic`

* **Servidor de Modelos Locais:** Ollama

  * **LLM Orquestrador (Linguagem Natural e JSON):** `qwen2.5:7b` ou `llama3.2:3b`

  * **Modelo Especialista em Química:** `chemma-2b` (executado via API `/api/generate` com `raw: True`)

* **Busca Química Determinística:** API REST do PubChem (`requests` ou `httpx`)

* **Validação e Renderização 2D:** `rdkit`

* **Interface de Sala de Aula (Fase 2):** Streamlit (protótipo rápido) ou FastAPI + frontend simples

## 3. Arquitetura do Grafo (LangGraph)

O fluxo é modelado como uma máquina de estados com aresta condicional para lidar com eventuais erros químicos (SMILES inválidos ou propriedades fora do alvo) gerados pelo Chemma-2B.

```mermaid
graph TD
    A[Entrada do Aluno] --> B[extrair_intencao]
    B --> C[buscar_pubchem]
    C --> D[gerar_chemma]
    D --> E[validar_rdkit]
    E -->|Inválido ou fora do alvo & tentativas < max| F[ajustar_parametros]
    F --> D
    E -->|Válido ou atingiu max_retries| G[explicar_resultado]
    G --> H[Saída: Imagem 2D + Explicação]
```

### Responsabilidade de Cada Nó

1. **`extrair_intencao` (LLM Orquestrador - Structured Output):**

   * Recebe o pedido em português.

   * Extrai um JSON validado por Pydantic contendo: `molecula_base` (nome em inglês para o PubChem), `similaridade_alvo` (padrão `0.70`), `clogp_alvo`, `qed_alvo`, `sas_alvo`, etc.

2. **`buscar_pubchem` (Python Puro):**

   * Consulta a API do PubChem para obter o SMILES canônico exato da molécula de referência.

   * Calcula as propriedades base (cLogP, massa molar, etc.) via RDKit para comparação futura.

3. **`gerar_chemma` (Python Puro + Ollama `/api/generate`):**

   * Monta o prompt estruturado com as tags do Chemma-2B (ex.: `[SIMILAR]... 0.70[/SIMILAR][CLOGP]1.5[/CLOGP][START_SMILES]`).

   * Envia com `raw: True` e `stop: ["[END_SMILES]"]`.

4. **`validar_rdkit` (Python Puro + RDKit):**

   * Verifica se o SMILES gerado é quimicamente válido (`Chem.MolFromSmiles`).

   * Calcula o `MolLogP` real e a similaridade de Tanimoto (Morgan Fingerprint) em relação à molécula original.

   * Se aprovado, gera a imagem 2D (`.png` ou base64).

5. **`ajustar_parametros` (Nó de Retry):**

   * Acionado pela aresta condicional quando o RDKit rejeita a molécula ou os valores ficam muito distantes da meta.

   * Incrementa `tentativas`, aumenta levemente a `temperature` (ex.: $+0.1$) e, se necessário, relaxa a restrição de similaridade (ex.: $-0.05$).

6. **`explicar_resultado` (LLM Orquestrador - Chat):**

   * Recebe os dados estruturados (molécula original vs. gerada, propriedades antes vs. depois).

   * Gera um feedback didático explicando quais grupos funcionais foram alterados e por que isso afetou a propriedade desejada. Se falhar após o limite de tentativas, explica o possível conflito químico ao aluno.

## 4. Modelagem do Estado (`AgentState`)

Campos principais do `TypedDict` compartilhado entre os nós:

* `pedido_usuario: str` — Texto original do aluno.

* `molecula_base_nome: str` — Nome padronizado em inglês.

* `smiles_base: str` — SMILES canônico retornado pelo PubChem.

* `props_base: dict` — Propriedades reais da molécula original calculadas pelo RDKit.

* `parametros_alvo: dict` — Restrições extraídas (`similaridade`, `clogp`, `sas`, etc.).

* `smiles_gerado: Optional[str]` — Último SMILES retornado pelo Chemma-2B.

* `props_geradas: Optional[dict]` — Propriedades reais da molécula gerada.

* `valido: bool` — Flag de aprovação do RDKit.

* `motivo_erro: Optional[str]` — Razão da reprovação (ex.: *"Valência inválida"* ou *"cLogP fora da margem"*).

* `tentativas: int` — Contador de iterações do loop.

* `max_tentativas: int` — Limite de segurança (recomendado: `3` a `5`).

* `temperatura: float` — Temperatura atual enviada ao Chemma-2B (inicia em `0.7`).

* `imagem_path: Optional[str]` — Caminho ou base64 da estrutura 2D renderizada.

* `explicacao_final: str` — Resposta didática para o estudante.

## 5. Estrutura de Pastas Sugerida

```text
chemma-tutor/
├── .env                    # URLs do Ollama, limites de retry, nomes dos modelos
├── .python-version         # Versão do Python fixada pelo uv (ex.: 3.11)
├── pyproject.toml          # Metadados e dependências gerenciadas pelo uv
├── uv.lock                 # Lockfile determinístico gerado pelo uv
├── app.py                  # Interface Streamlit para uso em sala de aula
└── src/
    ├── __init__.py
    ├── state.py            # Definição do AgentState e schemas Pydantic
    ├── tools/
    │   ├── pubchem.py      # Consulta determinística à API do PubChem
    │   ├── chemma.py       # Cliente HTTP para o Chemma-2B (raw: True)
    │   └── rdkit_utils.py  # Validação, cálculo de propriedades e desenho 2D
    └── graph/
        ├── nodes.py        # Implementação dos nós do LangGraph
        └── workflow.py     # Montagem do StateGraph, arestas e compilação
```

## 6. Fases de Implementação

### Fase 1: Ambiente e Ferramentas Base (MVP Técnico)

* [ ] Inicializar o projeto com `uv init chemma-tutor --python 3.11` e instalar dependências com `uv add langgraph pydantic httpx rdkit streamlit python-dotenv`.

* [ ] Configurar o Ollama localmente com o modelo orquestrador (`qwen2.5` ou `llama3.2`) e importar o GGUF do `chemma-2b`.

* [ ] Implementar e testar isoladamente `pubchem.py`, `chemma.py` e `rdkit_utils.py` executando com `uv run python ...`.

* [ ] Validar que o Chemma-2B responde corretamente com `raw: True` e que o RDKit renderiza as moléculas geradas.

### Fase 2: Construção do Grafo no LangGraph

* [ ] Definir o `AgentState` e o schema Pydantic para extração de intenção.

* [ ] Implementar os nós em `nodes.py` e conectar o `StateGraph` em `workflow.py`.

* [ ] Implementar a aresta condicional de validação + loop de retry com ajuste de temperatura.

* [ ] Testar o fluxo via linha de comando (`uv run python ...`) com 5 casos clássicos de Química Orgânica (ibuprofeno, aspirina, paracetamol, cafeína, dipirona).

### Fase 3: Camada Pedagógica e Interface

* [ ] Refinar o prompt do nó `explicar_resultado` para adotar tom didático adequado ao nível da turma.

* [ ] Criar uma interface limpa em **Streamlit** (executada via `uv run streamlit run app.py`) exibindo:

  * Campo de texto para o aluno.

  * Comparação lado a lado (Imagem 2D Original vs. Imagem 2D Gerada).

  * Tabela de propriedades calculadas pelo RDKit (Antes vs. Depois).

  * Indicador visual de quantas tentativas o grafo precisou (ótimo para discutir limitações de IA em aula).

### Fase 4: Evolução (Opcional)

* [ ] Adicionar `MemorySaver` (Checkpointer do LangGraph) para permitir refinamentos em múltiplos turnos (*"agora deixe essa mesma molécula mais fácil de sintetizar"*).

* [ ] Gerar uma grade com os 3 melhores candidatos em vez de apenas 1.

## 7. Riscos Comuns e Mitigações

| Risco | Impacto | Mitigação |
| ----- | ----- | ----- |
| **LLM alucinar o SMILES** | Erro químico logo na entrada. | O LLM extrai apenas o *nome* da molécula; o SMILES vem exclusivamente da API do PubChem. |
| **Loop infinito no retry** | Travamento da aplicação. | Travar o grafo com `max_tentativas = 5` e enviar o relatório de falha para o nó de explicação. |
| **Conflito de memória VRAM** | Lentidão ao alternar entre o LLM e o Chemma-2B no Ollama. | Usar modelos quantizados (Q4_K_M) de 2B a 3B para caberem juntos na RAM/VRAM de notebooks comuns. |
| **Restrições quimicamente impossíveis** | Todas as tentativas falham no RDKit. | Relaxar gradualmente a similaridade no nó `ajustar_parametros` e usar o erro como momento didático. |