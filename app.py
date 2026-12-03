"""Interface de sala de aula (Streamlit).

Execute com:  uv run streamlit run app.py
"""
from __future__ import annotations

import httpx
import streamlit as st

from chemma_tutor.config import Config
from chemma_tutor.graph.workflow import construir_grafo
from chemma_tutor.state import estado_inicial
from chemma_tutor.tools.chemma import ClienteChemma
from chemma_tutor.tools.orquestrador import ChaveAusente

st.set_page_config(page_title="Tutor de Química Orgânica", page_icon="⚗️", layout="wide")

ROTULOS = {
    "formula": "Fórmula molecular",
    "massa_molar": "Massa molar (g/mol)",
    "clogp": "cLogP",
    "tpsa": "TPSA (Å²)",
    "qed": "QED",
    "doadores_h": "Doadores de H",
    "aceptores_h": "Aceptores de H",
    "ligacoes_rotacionaveis": "Ligações rotacionáveis",
    "aneis_aromaticos": "Anéis aromáticos",
}


@st.cache_resource
def carregar():
    cfg = Config.do_ambiente()
    return cfg, construir_grafo(cfg)


try:
    cfg, grafo = carregar()
except ChaveAusente as erro:
    st.error(str(erro))
    st.stop()

st.title("⚗️ Tutor de Química Orgânica")
st.caption(
    "As moléculas geradas são **exercícios estruturais**. A ferramenta não faz "
    "afirmações sobre atividade biológica, segurança ou rota de síntese."
)

with st.sidebar:
    st.subheader("Configuração")
    st.text(f"Orquestrador: {cfg.descricao_orquestrador}")
    st.text(f"Especialista: Ollama · {cfg.modelo_chemma}")
    st.text(f"Candidatos/lote: {cfg.n_candidatos}")
    if cfg.orquestrador_e_remoto:
        st.caption(
            "⚠️ O orquestrador é remoto: o pedido do aluno e os dados da "
            "molécula são enviados à API da DeepSeek. O Chemma segue local."
        )
    nivel = st.radio("Nível da turma", ["tecnico", "superior"],
                     format_func=lambda n: "Técnico" if n == "tecnico" else "Superior")
    if not ClienteChemma(cfg.ollama_url, cfg.modelo_chemma).disponivel():
        st.error(f"Modelo `{cfg.modelo_chemma}` não encontrado no Ollama.")

pedido = st.text_input(
    "O que você quer investigar?",
    placeholder="Ex.: crie um derivado do ibuprofeno menos lipofílico",
)

if st.button("Gerar", type="primary", disabled=not pedido):
    try:
        with st.spinner("Consultando o PubChem, gerando candidatos e validando..."):
            final = grafo.invoke(
                estado_inicial(pedido, nivel_turma=nivel,
                               max_tentativas=cfg.max_tentativas,
                               temperatura=cfg.temperatura)
            )
    except httpx.TimeoutException:
        st.error(
            f"O orquestrador ({cfg.descricao_orquestrador}) não respondeu em "
            f"{cfg.timeout_orquestrador:.0f}s."
            + (
                "\n\nEm CPU, os dois modelos disputam processador. Aumente "
                "`TIMEOUT_ORQUESTRADOR` no `.env` ou troque para "
                "`PROVEDOR_ORQUESTRADOR=deepseek`."
                if not cfg.orquestrador_e_remoto
                else "\n\nVerifique a conexão de rede."
            )
        )
        st.stop()
    except httpx.HTTPStatusError as erro:
        st.error(f"A API do orquestrador recusou a chamada: {erro.response.status_code}.")
        st.stop()
    except httpx.HTTPError as erro:
        st.error(f"Falha de comunicação com o orquestrador: {type(erro).__name__}.")
        st.stop()

    if not final.get("valido"):
        st.warning(f"Nenhuma molécula passou na validação. Motivo: {final.get('motivo_erro')}")
    else:
        esq, dir_ = st.columns(2)
        with esq:
            st.subheader("Molécula base")
            st.markdown(f"`{final['smiles_base']}`")
            if final.get("imagem_base_base64"):
                st.image(final["imagem_base_base64"])
        with dir_:
            st.subheader("Molécula gerada")
            st.markdown(f"`{final['smiles_gerado']}`")
            if final.get("imagem_base64"):
                st.image(final["imagem_base64"])

        st.subheader("Propriedades calculadas pelo RDKit")
        base, gerada = final["props_base"], final["props_geradas"]
        st.dataframe(
            [
                {"Propriedade": ROTULOS.get(k, k), "Antes": base[k], "Depois": gerada[k]}
                for k in ROTULOS if k in base and k in gerada
            ],
            hide_index=True,
            use_container_width=True,
        )

    aprovados = sum(1 for c in final.get("candidatos", []) if c.get("aprovado"))
    total = len(final.get("candidatos", []))
    st.info(
        f"Tentativas do grafo: **{final.get('tentativas', 0) + 1}** · "
        f"candidatos aprovados no último lote: **{aprovados}/{total}** · "
        f"Tanimoto obtido: **{final.get('tanimoto_obtido')}** "
        f"(alvo: {final.get('parametros_alvo', {}).get('similaridade')})"
    )

    if final.get("explicacao_final"):
        st.subheader("Explicação")
        st.write(final["explicacao_final"])

    with st.expander("Ver todos os candidatos do lote"):
        st.dataframe(final.get("candidatos", []), hide_index=True, use_container_width=True)
