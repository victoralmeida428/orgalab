"""Estado compartilhado entre os nós do grafo e schemas de extração."""
from __future__ import annotations

from typing import Annotated, Literal, Optional, TypedDict

from pydantic import BaseModel, Field


class IntencaoPedido(BaseModel):
    """Schema que o LLM orquestrador preenche a partir do pedido do aluno.

    Deliberadamente pequeno: modelos 3B erram com frequência em structured
    output, e cada campo extra aumenta a chance de falha (§3.1 do plano).
    """

    molecula_base: str = Field(
        description="Nome da molécula de referência, em inglês, para o PubChem"
    )
    similaridade_alvo: float = Field(
        default=0.70, ge=0.0, le=1.0,
        description="Tanimoto desejado em relação à molécula base",
    )
    clogp_alvo: Optional[float] = Field(
        default=None,
        description="cLogP desejado. Menor que o da base = menos lipofílica",
    )
    objetivo: str = Field(
        default="",
        description="O que o aluno pediu, em uma frase curta",
    )


class Candidato(TypedDict, total=False):
    """Um candidato gerado pelo Chemma, já avaliado pelo RDKit."""

    smiles: str
    aprovado: bool
    motivo: Optional[str]
    tanimoto: Optional[float]
    propriedades: dict


class AgentState(TypedDict, total=False):
    """Estado do grafo. Todos os campos são opcionais durante a execução."""

    # Entrada
    pedido_usuario: str
    nivel_turma: Literal["tecnico", "superior"]

    # Intenção extraída
    molecula_base_nome: str
    parametros_alvo: dict
    objetivo: str

    # Referência vinda do PubChem (já canonicalizada)
    smiles_base: str
    props_base: dict
    cid_base: Optional[int]

    # Geração
    candidatos: list[Candidato]
    rejeitados: list[str]
    smiles_gerado: Optional[str]
    props_geradas: Optional[dict]
    tanimoto_obtido: Optional[float]

    # Controle do loop
    valido: bool
    motivo_erro: Optional[str]
    tentativas: int
    max_tentativas: int
    temperatura: float

    # Saída
    diferencas: Optional[dict]
    imagem_base64: Optional[str]
    imagem_base_base64: Optional[str]
    explicacao_final: str


def estado_inicial(
    pedido: str,
    nivel_turma: str = "tecnico",
    max_tentativas: int = 3,
    temperatura: float = 1.0,
) -> AgentState:
    return AgentState(
        pedido_usuario=pedido,
        nivel_turma=nivel_turma,  # type: ignore[arg-type]
        candidatos=[],
        rejeitados=[],
        valido=False,
        tentativas=0,
        max_tentativas=max_tentativas,
        temperatura=temperatura,
    )
