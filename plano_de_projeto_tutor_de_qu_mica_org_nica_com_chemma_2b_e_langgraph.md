# Plano de Projeto: Assistente de Química Orgânica com Chemma-2B e LangGraph

> **Status:** validação técnica (spike) concluída em 03/12/2026. O Chemma-2B foi confirmado como viável, com três correções no plano original — ver §8. As seções abaixo já incorporam os achados.

## 1. Visão Geral e Objetivo Pedagógico

Este projeto consiste em uma ferramenta educacional voltada para aulas de **Química Orgânica** (ensino técnico e superior), **100% local por padrão** — ver §2.2 para a alternativa com orquestrador remoto. O sistema permite que estudantes façam pedidos em linguagem natural (ex.: *"crie um derivado do ibuprofeno menos lipofílico"*) e recebam estruturas moleculares válidas, renderizadas em 2D, acompanhadas de uma explicação didática sobre as alterações estruturais e de propriedades.

Para unir a fluência de linguagem natural com precisão quimioinformática, o sistema utiliza uma arquitetura de **orquestrador + modelo especialista** gerenciada pelo **LangGraph**, com geração em lote e filtragem determinística.

**Enquadramento pedagógico.** As moléculas geradas são exercícios estruturais. A ferramenta não faz — e a interface não deve sugerir — qualquer afirmação sobre atividade biológica, segurança ou rota de síntese. Esse limite é, ele próprio, material de aula sobre o que IA generativa pode e não pode fazer.

## 2. Stack Tecnológica

* **Linguagem e Gerenciamento de Ambiente:** Python 3.12 gerenciado via **`uv`** (`pyproject.toml` + `uv.lock`)

* **Orquestração e Fluxo de Estados:** `langgraph` + `pydantic`

* **Servidor de Modelos Locais:** Ollama 0.23+

  * **LLM Orquestrador (Linguagem Natural e JSON):** `llama3.2:3b` — o `qwen2.5:7b` foi descartado: a máquina-alvo não tem GPU, e alternar um 7B com o Chemma a cada nó do grafo inviabiliza o uso em sala.

  * **Modelo Especialista em Química:** `chemma-2b-fix` (executado via API `/api/generate` com `raw: True`)

* **Busca Química Determinística:** API REST do PubChem (`httpx`)

* **Validação e Renderização 2D:** `rdkit`

* **Interface de Sala de Aula (Fase 3):** Streamlit

### 2.1 Obtenção do modelo Chemma-2B

O repositório `yerevann/chemma-2b` publica apenas os pesos em `safetensors` (10 GB, F32). **Não existe GGUF oficial, e o GGUF de terceiros disponível está quebrado** — ver §8.1. O modelo precisa ser convertido a partir do original:

1. Baixar os pesos de `yerevann/chemma-2b`.
2. Obter um `tokenizer.model` do Gemma-2B (ex.: do repositório aberto `unsloth/gemma-2b`; o do Google é *gated*).
3. **Corrigir o tokenizer:** renomear os tokens de id 7 a 76 de `<unused0..69>` para as tags de propriedade do Chemma, com tipo `USER_DEFINED`. Os nomes corretos estão em `tokenizer.json` do próprio Chemma. Sem essa correção o modelo não reconhece as tags.
4. Converter com `convert_hf_to_gguf.py` do llama.cpp (`--outtype q8_0`), que suporta `GemmaForCausalLM`.
5. Importar no Ollama via `Modelfile`. **Conferir que `ollama show` reporta `architecture: gemma`** — se reportar `llama`, a conversão está errada.

> **Licença:** os pesos do Chemma-2B são **CC BY-NC 4.0 (não comercial)**. Uso em sala de aula está coberto; qualquer versão comercializável da ferramenta está fora.

### 2.2 Orquestrador local ou remoto

O orquestrador é selecionável por `PROVEDOR_ORQUESTRADOR` no `.env`. **O Chemma nunca troca de provedor** — nenhum modelo de uso geral gera no formato de tags dele.

| | `ollama` (padrão) | `deepseek` |
| ----- | ----- | ----- |
| Privacidade | Nada sai da máquina | Pedido do aluno e dados da molécula vão para a API |
| Requisitos | Nenhum | Rede + `DEEPSEEK_API_KEY` |
| Desempenho em CPU | Disputa processador com o Chemma; o nó de explicação chega a estourar timeouts | Libera a CPU inteira para o Chemma |
| Qualidade do português | Limitada num 3B | Bem superior |
| Custo | Zero | ~US$ 0,15–0,30 por 1M de tokens de entrada (`deepseek-flash`) |

Detalhes de implementação que a documentação da DeepSeek impõe:

* Modelos atuais: **`deepseek-flash`** e **`deepseek-v4-pro`**. Os nomes `deepseek-chat` e `deepseek-reasoner` não constam mais.
* **Não há JSON Schema estrito** — apenas `response_format: {"type": "json_object"}`. O schema precisa ser descrito por exemplo no prompt, e a palavra "json" tem que aparecer nele.
* Quando a saída não é JSON reconhecível, a API devolve o conteúdo **preenchido só com espaços**, mesmo com `finish_reason: "stop"`. O cliente trata isso como falha e cai no fallback.
* `thinking` vem ligado por padrão, encarece e atrasa sem ganho aqui — e nesse modo a `temperature` é ignorada. O cliente envia `reasoning_effort: "none"`.

## 3. Arquitetura do Grafo (LangGraph)

O fluxo é modelado como uma máquina de estados. O nó gerador produz **k candidatos por chamada** e o nó de validação filtra; a aresta condicional existe para o caso de nenhum candidato passar nos filtros.

```mermaid
graph TD
    A[Entrada do Aluno] --> B[extrair_intencao]
    B --> C[buscar_pubchem]
    C --> D[gerar_chemma]
    D --> E[validar_rdkit]
    E -->|Nenhum candidato aprovado & tentativas < max| F[ajustar_parametros]
    F --> D
    E -->|Há candidato aprovado ou atingiu max_tentativas| G[explicar_resultado]
    G --> H[Saída: Imagem 2D + Explicação]
```

### Responsabilidade de Cada Nó

1. **`extrair_intencao` (LLM Orquestrador - Structured Output):**

   * Recebe o pedido em português.

   * Extrai um JSON validado por Pydantic contendo: `molecula_base` (nome em inglês para o PubChem), `similaridade_alvo` (padrão `0.70`), `clogp_alvo`, `qed_alvo`, `sas_alvo`, etc.

   * **Schema mínimo (3–4 campos) e `format` com JSON Schema do Ollama.** Modelos 3B falham com frequência em structured output; havendo falha, aplicar defaults e pedir confirmação ao aluno em vez de derrubar o grafo.

   * Dicionário pt→en para os casos de aula (dipirona → metamizole, etc.). Nomes em português geralmente não resolvem no PubChem.

2. **`buscar_pubchem` (Python Puro):**

   * Consulta a API do PubChem para obter o SMILES da molécula de referência (respeitar ~5 req/s; cachear em disco).

   * **Canonicaliza o SMILES via RDKit** (`Chem.MolToSmiles(Chem.MolFromSmiles(smi))`) antes de qualquer uso. O PubChem devolve forma Kekulé maiúscula; o Chemma foi treinado em SMILES canônico do RDKit (aromáticos minúsculos). Usar a forma do PubChem direto **praticamente dobra o erro** — ver §8.3.

   * Calcula as propriedades base (cLogP, massa molar, etc.) via RDKit para comparação futura.

3. **`gerar_chemma` (Python Puro + Ollama `/api/generate`):**

   * Monta o prompt no formato exato do treino:

     ```
     <bos>[CLOGP]2.00[/CLOGP][SIMILAR]<SMILES canônico> 0.70[/SIMILAR][START_SMILES]
     ```

     Observar: `<bos>` inicial; **espaço** entre o SMILES de referência e o valor de similaridade; **sem** espaço antes da tag de fechamento.

   * Envia com `raw: True` e `stop: ["[END_SMILES]"]`.

   * **Gera `k` candidatos (padrão 12), variando a seed.** O condicionamento de similaridade do modelo é fraco — ver §8.4 —, então a estratégia que funciona é amostrar em lote e filtrar, não gerar um e repetir.

4. **`validar_rdkit` (Python Puro + RDKit):**

   * Para cada candidato: verifica se o SMILES é parseável (`Chem.MolFromSmiles`).

   * **Filtros de adequação pedagógica:** rejeita multicomponentes/sais (SMILES com `.`), elementos fora do conjunto orgânico comum (C, H, N, O, S, P, F, Cl, Br, I) e moléculas idênticas à base (Tanimoto = 1,0 — modo de falha silencioso).

   * Calcula `MolLogP` e similaridade de Tanimoto (Morgan, raio 2) de cada candidato; ordena e escolhe o melhor.

   * **Distingue dois tipos de falha**, que exigem tratamentos diferentes: SMILES inválido (problema do modelo → nova amostragem) e propriedade fora do alvo (problema da restrição → relaxar a meta).

   * Gera a imagem 2D em base64.

5. **`ajustar_parametros` (Nó de Retry):**

   * Acionado quando nenhum candidato do lote passou nos filtros.

   * Incrementa `tentativas`, acumula os SMILES já rejeitados (para descartar repetições) e relaxa a restrição de similaridade (ex.: $-0.05$). **Aumentar a temperatura tem efeito desprezível** sobre a aderência ao alvo — ver §8.4 —, então não é a alavanca principal.

6. **`explicar_resultado` (LLM Orquestrador - Chat):**

   * **Recebe fatos já calculados pelo RDKit**, não deduz química: MCS entre base e gerada, grupos funcionais que entraram e saíram, deltas numéricos de propriedade. O LLM apenas verbaliza. Sem isso, um 3B inventa justificativas que o aluno não tem como auditar — o risco de alucinação, expulso pela porta da frente em `buscar_pubchem`, voltaria pela de trás.

   * Se falhar após o limite de tentativas, explica o possível conflito químico ao aluno.

## 4. Modelagem do Estado (`AgentState`)

Campos principais do `TypedDict` compartilhado entre os nós:

* `pedido_usuario: str` — Texto original do aluno.

* `nivel_turma: str` — `tecnico` ou `superior`; ajusta o tom da explicação.

* `molecula_base_nome: str` — Nome padronizado em inglês.

* `smiles_base: str` — SMILES **canonicalizado pelo RDKit** a partir do PubChem.

* `props_base: dict` — Propriedades reais da molécula original calculadas pelo RDKit.

* `parametros_alvo: dict` — Restrições extraídas (`similaridade`, `clogp`, `sas`, etc.).

* `candidatos: list[dict]` — Lote retornado pelo Chemma, já avaliado (smiles, tanimoto, clogp, status).

* `smiles_gerado: Optional[str]` — Melhor candidato aprovado.

* `props_geradas: Optional[dict]` — Propriedades reais da molécula escolhida.

* `rejeitados: list[str]` — SMILES já descartados, para evitar repetição entre tentativas.

* `valido: bool` — Flag de aprovação do RDKit.

* `motivo_erro: Optional[str]` — Razão da reprovação (ex.: *"Valência inválida"*, *"sal/multicomponente"*, *"cLogP fora da margem"*).

* `diferencas: Optional[dict]` — Diff estrutural calculado pelo RDKit, insumo do nó de explicação.

* `tentativas: int` — Contador de iterações do loop.

* `max_tentativas: int` — Limite de segurança (recomendado: `3`).

* `temperatura: float` — Temperatura enviada ao Chemma-2B (`1.0`).

* `imagem_base64: Optional[str]` — Estrutura 2D renderizada.

* `explicacao_final: str` — Resposta didática para o estudante.

## 5. Estrutura de Pastas

```text
orgalab/
├── .env                    # URLs do Ollama, limites de retry, nomes dos modelos
├── .env.example            # Modelo versionável do .env
├── .python-version         # Versão do Python fixada pelo uv
├── pyproject.toml          # Metadados e dependências gerenciadas pelo uv
├── uv.lock                 # Lockfile determinístico gerado pelo uv
├── app.py                  # Interface Streamlit para uso em sala de aula
├── src/chemma_tutor/
│   ├── __init__.py
│   ├── config.py           # Configuração lida do ambiente
│   ├── state.py            # AgentState e schemas Pydantic
│   ├── tools/
│   │   ├── pubchem.py      # Consulta determinística ao PubChem (com cache)
│   │   ├── chemma.py       # Cliente HTTP para o Chemma-2B (raw: True)
│   │   └── rdkit_utils.py  # Validação, filtros, propriedades, diff e desenho 2D
│   └── graph/
│       ├── nodes.py        # Implementação dos nós do LangGraph
│       └── workflow.py     # Montagem do StateGraph, arestas e compilação
└── tests/                  # Clientes injetáveis permitem testar sem Ollama no ar
```

## 6. Fases de Implementação

### Fase 1: Ambiente e Ferramentas Base (MVP Técnico) — ✅ concluída no spike

* [x] Validar que o Chemma-2B existe, é obtível e responde com `raw: True`.

* [x] Converter o GGUF corretamente e importar no Ollama (`chemma-2b-fix`).

* [x] Confirmar que o RDKit valida e calcula propriedades das moléculas geradas.

* [x] Determinar o formato de prompt correto e medir a aderência aos alvos.

* [ ] Instalar o modelo orquestrador (`ollama pull llama3.2:3b`).

### Fase 2: Construção do Grafo no LangGraph — ✅ concluída

* [x] Definir o `AgentState` e o schema Pydantic para extração de intenção.

* [x] Implementar os nós em `nodes.py` e conectar o `StateGraph` em `workflow.py`.

* [x] Implementar a geração em lote + filtragem e a aresta condicional de retry.

* [x] Suíte de testes sem dependência de Ollama nem de rede (clientes injetáveis).

* [ ] Testar o fluxo com os 5 casos clássicos (até aqui só o ibuprofeno foi validado ponta a ponta: Tanimoto 0,733, cLogP 3,07 → 1,76, em 72 s com orquestrador DeepSeek).

### Fase 3: Camada Pedagógica e Interface

**Já concluído:** diff estrutural determinístico (MCS + grupos funcionais), interface Streamlit funcional (comparação lado a lado, tabela antes/depois, indicador de tentativas) e prompt de explicação com guarda anti-alucinação.

O que falta está organizado em seis blocos, em ordem de execução. Cada bloco tem um **portão verificável** — sem ele, não dá para saber se a camada pedagógica funciona, porque "a explicação ficou boa" não é um critério que o código consiga medir sozinho.

#### 3.1 Ampliar o vocabulário de pedidos

O Chemma aceita `[SAS]`, `[QED]` e `[TPSA]`, e `tools/chemma.py` já sabe enviá-las — mas `IntencaoPedido` só extrai `clogp_alvo`. Na prática, metade do vocabulário químico do modelo está inacessível ao aluno: *"mais fácil de sintetizar"* hoje cai no fallback. É a mudança de maior retorno por linha do projeto.

* [ ] Acrescentar `sas_alvo`, `qed_alvo` e `tpsa_alvo` ao schema de extração.
* [ ] Propagar os novos alvos em `gerar_chemma` e na função de custo de `escolher_melhor`.
* [ ] Estender o dicionário pt→en com as moléculas do currículo (hoje são 20).

**Portão:** *"crie um derivado do ibuprofeno mais fácil de sintetizar"* roda ponta a ponta e o SAS da molécula gerada é menor que o da base.

**Risco:** cada campo novo aumenta a chance de falha na extração estruturada. Medir a taxa de fallback antes e depois — se subir, dividir em duas chamadas em vez de inchar um schema só.

#### 3.2 Tornar a diferença visível

Hoje o aluno vê duas estruturas lado a lado e precisa achar a diferença sozinho. Esse é o maior salto pedagógico disponível, e o diff já está calculado — falta só desenhá-lo.

* [ ] Destacar no desenho os átomos fora do núcleo comum (`highlightAtoms` do `rdMolDraw2D`).
* [ ] Alinhar as duas estruturas pelo MCS, para que a comparação visual funcione de fato.
* [ ] Exibir os 3 melhores candidatos do lote, não só o vencedor — mostra que a IA gera hipóteses e que **alguém precisa escolher**.

**Portão:** um aluno que não leu o texto aponta corretamente o que mudou.

#### 3.3 Calibrar a explicação e criar o portão de qualidade

Ponto crítico da fase. Não existe como saber se a explicação está correta sem um químico olhando — nenhum teste automatizado cobre isso.

* [ ] Prompts efetivamente distintos para turma técnica e superior (hoje muda só uma linha).
* [ ] Montar um conjunto de referência com 10 casos: os 5 clássicos, 3 tensionados (etanol, colesterol, glicose) e 2 impossíveis.
* [ ] Revisão por professor registrando, para cada caso: erro químico (sim/não), adequação do tom, utilidade didática.

**Portão:** 8 dos 10 aprovados sem nenhuma correção química.

**Risco:** se a reprovação for alta, o problema não é o prompt — é que o LLM ainda está deduzindo em vez de verbalizar. A correção, nesse caso, é **pré-calcular mais fatos no RDKit**, não escrever um prompt melhor.

#### 3.4 Transformar o fracasso em aula

Quando nada passa nos filtros, hoje aparece um aviso seco. Mas o fracasso é o melhor momento didático da ferramenta.

* [ ] Tela dedicada ao caminho de falha.
* [ ] Mostrar o que foi tentado e por que cada candidato caiu — os motivos já estão em `candidatos[].motivo`.
* [ ] Explicar o conflito químico quando os alvos são contraditórios.

**Portão:** o pedido *"derivado da aspirina com cLogP 10 e similaridade 0,95"* produz uma explicação que o aluno entende.

#### 3.5 Blindar a aula

* [ ] Cache do **resultado completo**, não só da consulta ao PubChem.
* [ ] Seed fixa no modo demonstração.
* [ ] Alternância explícita entre "demonstração" e "ao vivo" na interface.

**Portão:** a aula inteira roda com a rede desligada.

> Com o orquestrador em DeepSeek, o cache deixa de ser conveniência e vira **requisito**: a aula passou a depender de internet. Ver §2.2.

#### 3.6 Levar para fora da tela

* [ ] Exportar o resultado (estruturas, tabela de propriedades e explicação) em PNG ou PDF, para o aluno levar e o professor projetar.

#### Ordem e dependências

3.1 vem antes de 3.3, porque o conjunto de avaliação precisa incluir os pedidos que 3.1 desbloqueia. 3.5 precisa estar pronto **antes da primeira aula real**. 3.2 é o bloco de maior impacto percebido e pode ser antecipado se houver demonstração marcada.

### Fase 4: Evolução (Opcional)

* [ ] Adicionar `MemorySaver` para refinamentos em múltiplos turnos.

* [ ] Exibir os 3 melhores candidatos do lote em vez de apenas 1 (o lote já é gerado).

## 7. Riscos Comuns e Mitigações

| Risco | Impacto | Mitigação |
| ----- | ----- | ----- |
| **LLM alucinar o SMILES** | Erro químico logo na entrada. | O LLM extrai apenas o *nome* da molécula; o SMILES vem exclusivamente da API do PubChem. |
| **LLM alucinar a explicação** | Aluno recebe justificativa química falsa e não tem como auditar. | O diff estrutural é calculado pelo RDKit; o LLM só verbaliza fatos prontos. |
| **SMILES fora da distribuição de treino** | Modelo perde a aromaticidade e ignora a molécula de referência. | Canonicalizar via RDKit antes de montar o prompt. |
| **Molécula gerada idêntica à base** | Passa na validação sem alteração alguma; falha silenciosa. | Rejeitar Tanimoto = 1,0 explicitamente. |
| **Moléculas válidas mas impróprias** | Sais, iodetos exóticos e espécies instáveis mostrados como "derivados". | Filtro de multicomponentes e de elementos permitidos. |
| **Loop infinito no retry** | Travamento da aplicação. | `max_tentativas = 3` e relatório de falha enviado ao nó de explicação. |
| **Conflito de memória / lentidão** | Troca de modelo no Ollama a cada nó. | Máquina sem GPU: usar orquestrador 3B e `keep_alive` explícito nas chamadas. |
| **Restrições quimicamente impossíveis** | Todas as tentativas falham. | Relaxar gradualmente a similaridade e usar o erro como momento didático. |
| **Demonstração ao vivo falhar em aula** | Perda de tempo de aula. | Cache dos casos clássicos; modo "ao vivo" apenas quando a variabilidade for o assunto. |
| **Qualidade da explicação não ser mensurável** | Erro químico plausível chega ao aluno sem ser notado. | Portão humano da §3.3: 10 casos de referência revisados por professor. Nenhum teste automatizado substitui isso. |
| **Dependência de internet em sala** | Com orquestrador remoto, queda de rede derruba a aula. | Cache de resultados completos (§3.5) e `PROVEDOR_ORQUESTRADOR=ollama` como plano B. |

## 8. Achados da Validação Técnica (spike de 03/12/2026)

Ambiente de referência: Ollama 0.23.0, sem GPU (CPU, 31 GB de RAM), Python 3.12, RDKit 2026.9.3.

### 8.1 O GGUF de terceiros está quebrado

O único GGUF público (`RichardErkhov/yerevann_-_chemma-2b-gguf`, ago/2024) produz apenas ruído — repetições do token `<bos>`. Causa raiz: **a conversão rotulou os pesos Gemma como arquitetura `llama`**. Gemma difere do Llama em embeddings atados, ativação GeGLU, `head_dim` 256 e offset de normalização; carregar um como o outro produz lixo. As 22 quantizações do repositório vêm da mesma conversão e herdam o defeito — não adianta tentar outra.

### 8.2 As tags de propriedade são tokens únicos, não strings

O YerevaNN reaproveitou os tokens `<unused0..69>` do Gemma como as 70 tags do Chemma: **`[START_SMILES]` é o token de id 7**, não a string `"[START_SMILES]"`. Converter com o `tokenizer.model` do Gemma sem corrigir os nomes faria a tag ser fatiada em pedaços comuns, e o modelo nunca veria o token que foi treinado para reconhecer. A correção dos ids 7–76 é obrigatória.

### 8.3 Canonicalização via RDKit é decisiva

Mesmo prompt, mesma molécula, mudando apenas a forma do SMILES de referência (12 amostras por célula):

| Referência enviada | Aromáticos | Tanimoto médio | Tanimoto máx |
| ----- | ----- | ----- | ----- |
| Ibuprofeno, forma do PubChem | 1/12 | 0,24 | 0,30 |
| Ibuprofeno, canônico RDKit | **12/12** | **0,44** | **0,59** |
| Aspirina, forma do PubChem | 5/11 | 0,29 | 0,48 |
| Aspirina, canônico RDKit | **11/11** | **0,47** | **0,67** |

Com a forma do PubChem o modelo perde o anel aromático e deixa de ancorar na referência.

### 8.4 O condicionamento de similaridade é fraco

Pedindo Tanimoto 0,70 a média fica em ~0,44; **pedir 0,90 não muda o resultado**, e a temperatura (0,3 / 0,7 / 1,0) também não. O alvo funciona como viés suave, não como restrição. Porém o *melhor de 12* alcança 0,59–0,67. Daí a decisão de gerar em lote e filtrar, em vez do retry sequencial originalmente previsto.

### 8.5 Qualidade e desempenho

* **SMILES válidos:** 27/30 (90%) no lote inicial; nenhuma repetição da molécula base.
* **Latência:** 2,7 s por geração em CPU (mín. 1,6 s / máx. 5,7 s) — confortável para uso em sala.
* **Conhecimento químico confirmado:** dado o SMILES da aspirina, o modelo previu `[FORMULA]C9H8O4` e `[TPSA]63.60`, ambos corretos.
* **Saídas impróprias observadas:** sais (`Cl.NCC(=O)Oc1ccccc1C(=O)O`), xantatos e cetonas halogenadas exóticas — daí o filtro de §3.4.
