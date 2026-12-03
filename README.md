# Tutor de Química Orgânica (Chemma-2B + LangGraph)

Ferramenta educacional **100% local** para aulas de Química Orgânica. O aluno
descreve o que quer em português (*"crie um derivado do ibuprofeno menos
lipofílico"*) e recebe uma estrutura 2D validada, a tabela de propriedades
antes/depois e uma explicação didática da mudança.

> As moléculas geradas são **exercícios estruturais**. A ferramenta não faz
> afirmações sobre atividade biológica, segurança ou rota de síntese.

Ver o [plano de projeto](plano_de_projeto_tutor_de_qu_mica_org_nica_com_chemma_2b_e_langgraph.md)
para a arquitetura completa e os achados da validação técnica.

## Pré-requisitos

1. **Ollama** rodando localmente.
2. **Modelo orquestrador.** Escolha um provedor em `.env`:

   - **Local** (padrão, `PROVEDOR_ORQUESTRADOR=ollama`):
     ```bash
     ollama pull llama3.2:3b
     ```
     Em máquina sem GPU os dois modelos disputam CPU e o nó de explicação
     fica lento — por isso `TIMEOUT_ORQUESTRADOR` tem folga.

   - **Remoto** (`PROVEDOR_ORQUESTRADOR=deepseek`): defina `DEEPSEEK_API_KEY`
     no `.env`. Libera a CPU para o Chemma e melhora bastante o português das
     explicações, mas o pedido do aluno sai da máquina.

   O **Chemma é sempre local** — nenhum modelo de uso geral gera no formato
   de tags dele.
3. **Chemma-2B convertido.** Não use o GGUF de terceiros do HuggingFace — ele
   está quebrado (arquitetura rotulada como `llama` em vez de `gemma`). O
   procedimento de conversão está na §2.1 do plano. Confirme com:
   ```bash
   ollama show chemma-2b-fix   # deve reportar architecture: gemma
   ```

## Instalação

```bash
uv sync
cp .env.example .env
```

## Uso

```bash
uv run streamlit run app.py     # interface de sala de aula
uv run pytest                   # testes (não precisam de Ollama nem de rede)
```

## Arquitetura

```
pedido do aluno
   -> extrair_intencao     (LLM orquestrador, structured output)
   -> buscar_pubchem       (SMILES determinístico + canonicalização RDKit)
   -> gerar_chemma         (lote de k candidatos)
   -> validar_rdkit        (parse, filtros, Tanimoto, escolha do melhor)
        |-- nenhum aprovado --> ajustar_parametros --> volta a gerar
   -> explicar_resultado   (LLM verbaliza fatos calculados pelo RDKit)
```

Três decisões que vieram da validação técnica e que não devem ser revertidas
sem medir de novo:

- **O SMILES do PubChem é canonicalizado pelo RDKit** antes de entrar no
  prompt. Sem isso o Chemma perde a aromaticidade e deixa de ancorar na
  molécula de referência — o erro praticamente dobra.
- **Geração em lote, não retry sequencial.** O condicionamento de similaridade
  do modelo é fraco e insensível à temperatura; o que funciona é amostrar `k`
  e filtrar.
- **O LLM nunca calcula química.** SMILES vem do PubChem, propriedades e diff
  estrutural vêm do RDKit. O LLM só verbaliza fatos prontos.
