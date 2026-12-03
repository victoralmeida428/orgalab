"""Implementação dos nós do LangGraph.

Todos os nós recebem suas dependências por injeção (ver `construir_nos`),
para que o grafo possa ser testado sem Ollama nem rede.
"""
from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Callable

from rdkit import Chem

from ..state import AgentState
from ..tools import rdkit_utils as rq
from ..tools.chemma import ClienteChemma, montar_prompt
from ..tools.orquestrador import Orquestrador
from ..tools.pubchem import ClientePubChem, MoleculaNaoEncontrada

log = logging.getLogger(__name__)


def construir_nos(
    pubchem: ClientePubChem,
    chemma: ClienteChemma,
    orquestrador: Orquestrador,
    n_candidatos: int = 12,
) -> dict[str, Callable[[AgentState], AgentState]]:
    """Devolve os nós já ligados às suas dependências."""

    def extrair_intencao(estado: AgentState) -> AgentState:
        intencao, aviso = orquestrador.extrair_intencao(estado["pedido_usuario"])
        if aviso:
            log.warning("fallback na extração de intenção: %s", aviso)
        return {
            **estado,
            "molecula_base_nome": intencao.molecula_base,
            "objetivo": intencao.objetivo,
            "parametros_alvo": {
                "similaridade": intencao.similaridade_alvo,
                "clogp": intencao.clogp_alvo,
            },
            "motivo_erro": aviso,
        }

    def buscar_pubchem(estado: AgentState) -> AgentState:
        try:
            dados = pubchem.buscar(estado["molecula_base_nome"])
        except MoleculaNaoEncontrada as erro:
            return {**estado, "valido": False, "motivo_erro": str(erro)}

        # Canonicalização: passo decisivo, ver §8.3 do plano.
        smiles = rq.canonicalizar(dados["smiles"])
        return {
            **estado,
            "smiles_base": smiles,
            "cid_base": dados.get("cid"),
            "props_base": rq.propriedades_de_smiles(smiles),
            "imagem_base_base64": rq.desenhar_2d(smiles),
            "motivo_erro": None,
        }

    def gerar_chemma(estado: AgentState) -> AgentState:
        alvos = estado.get("parametros_alvo", {})
        prompt = montar_prompt(
            estado["smiles_base"],
            similaridade=alvos.get("similaridade", 0.70),
            **({"clogp": alvos["clogp"]} if alvos.get("clogp") is not None else {}),
        )
        brutos = chemma.gerar_lote(
            prompt, n=n_candidatos, temperatura=estado.get("temperatura", 1.0)
        )
        return {**estado, "candidatos": [{"bruto": b} for b in brutos]}  # type: ignore[list-item]

    def validar_rdkit(estado: AgentState) -> AgentState:
        mol_base = Chem.MolFromSmiles(estado["smiles_base"])
        rejeitados = set(estado.get("rejeitados", []))

        avaliacoes = []
        for candidato in estado.get("candidatos", []):
            avaliacao = rq.avaliar_candidato(candidato.get("bruto", ""), mol_base)
            if avaliacao.smiles in rejeitados:
                avaliacao.aprovado = False
                avaliacao.motivo = "já descartada em tentativa anterior"
            avaliacoes.append(avaliacao)

        alvos = estado.get("parametros_alvo", {})
        melhor = rq.escolher_melhor(
            avaliacoes,
            similaridade_alvo=alvos.get("similaridade", 0.70),
            clogp_alvo=alvos.get("clogp"),
        )

        novos_rejeitados = rejeitados | {
            a.smiles for a in avaliacoes if a.smiles and not a.aprovado
        }

        if melhor is None:
            motivos = {a.motivo for a in avaliacoes if a.motivo}
            return {
                **estado,
                "candidatos": [asdict(a) for a in avaliacoes],
                "rejeitados": sorted(novos_rejeitados),
                "valido": False,
                "motivo_erro": "; ".join(sorted(motivos)) or "nenhum candidato aprovado",
            }

        return {
            **estado,
            "candidatos": [asdict(a) for a in avaliacoes],
            "rejeitados": sorted(novos_rejeitados),
            "valido": True,
            "smiles_gerado": melhor.smiles,
            "props_geradas": melhor.propriedades,
            "tanimoto_obtido": melhor.tanimoto,
            "imagem_base64": rq.desenhar_2d(melhor.smiles),
            "diferencas": rq.diferencas_estruturais(estado["smiles_base"], melhor.smiles),
            "motivo_erro": None,
        }

    def ajustar_parametros(estado: AgentState) -> AgentState:
        alvos = dict(estado.get("parametros_alvo", {}))
        # Relaxar a similaridade é a alavanca útil; mexer na temperatura não é (§8.4).
        alvos["similaridade"] = max(0.30, alvos.get("similaridade", 0.70) - 0.05)
        return {
            **estado,
            "parametros_alvo": alvos,
            "tentativas": estado.get("tentativas", 0) + 1,
        }

    def explicar_resultado(estado: AgentState) -> AgentState:
        if not estado.get("valido"):
            fatos = {
                "situacao": "nenhuma molécula passou na validação",
                "molecula_base": estado.get("smiles_base"),
                "objetivo": estado.get("objetivo"),
                "motivo": estado.get("motivo_erro"),
                "tentativas": estado.get("tentativas"),
            }
        else:
            fatos = {
                "situacao": "molécula gerada e validada",
                "objetivo": estado.get("objetivo"),
                "molecula_base": estado.get("smiles_base"),
                "molecula_gerada": estado.get("smiles_gerado"),
                "similaridade_pedida": estado.get("parametros_alvo", {}).get("similaridade"),
                **(estado.get("diferencas") or {}),
            }
        return {**estado, "explicacao_final": orquestrador.explicar(
            fatos, estado.get("nivel_turma", "tecnico")
        )}

    return {
        "extrair_intencao": extrair_intencao,
        "buscar_pubchem": buscar_pubchem,
        "gerar_chemma": gerar_chemma,
        "validar_rdkit": validar_rdkit,
        "ajustar_parametros": ajustar_parametros,
        "explicar_resultado": explicar_resultado,
    }


def decidir_apos_validacao(estado: AgentState) -> str:
    """Aresta condicional: segue para a explicação ou tenta de novo."""
    if estado.get("valido"):
        return "explicar"
    if estado.get("tentativas", 0) >= estado.get("max_tentativas", 3):
        return "explicar"
    if not estado.get("smiles_base"):
        return "explicar"  # falha anterior ao PubChem; não adianta reamostrar
    return "ajustar"
