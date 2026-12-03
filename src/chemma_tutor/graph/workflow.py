"""Montagem do StateGraph."""
from __future__ import annotations

from typing import Optional

from langgraph.graph import END, START, StateGraph

from ..config import Config
from ..state import AgentState
from ..tools.chemma import ClienteChemma
from ..tools.orquestrador import Orquestrador, criar_orquestrador
from ..tools.pubchem import ClientePubChem
from .nodes import construir_nos, decidir_apos_validacao


def construir_grafo(
    config: Optional[Config] = None,
    pubchem: Optional[ClientePubChem] = None,
    chemma: Optional[ClienteChemma] = None,
    orquestrador: Optional[Orquestrador] = None,
):
    """Compila o grafo. Os clientes podem ser injetados para teste."""
    cfg = config or Config.do_ambiente()

    pubchem = pubchem or ClientePubChem(cache_dir=cfg.cache_dir)
    chemma = chemma or ClienteChemma(
        url_base=cfg.ollama_url, modelo=cfg.modelo_chemma, keep_alive=cfg.keep_alive
    )
    orquestrador = orquestrador or criar_orquestrador(cfg)

    nos = construir_nos(pubchem, chemma, orquestrador, n_candidatos=cfg.n_candidatos)

    grafo = StateGraph(AgentState)
    for nome, funcao in nos.items():
        grafo.add_node(nome, funcao)

    grafo.add_edge(START, "extrair_intencao")
    grafo.add_edge("extrair_intencao", "buscar_pubchem")
    grafo.add_edge("buscar_pubchem", "gerar_chemma")
    grafo.add_edge("gerar_chemma", "validar_rdkit")
    grafo.add_conditional_edges(
        "validar_rdkit",
        decidir_apos_validacao,
        {"ajustar": "ajustar_parametros", "explicar": "explicar_resultado"},
    )
    grafo.add_edge("ajustar_parametros", "gerar_chemma")
    grafo.add_edge("explicar_resultado", END)

    return grafo.compile()
