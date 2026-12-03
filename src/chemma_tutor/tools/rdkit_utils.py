"""Validação, filtros, propriedades, diff estrutural e desenho 2D.

Este módulo é a fonte de verdade química do projeto. Nenhum LLM calcula
propriedade nem deduz diferença estrutural: tudo passa por aqui.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Optional

from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, QED, rdFMCS, rdFingerprintGenerator
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.DataStructs import TanimotoSimilarity

from .formato import limpar_saida

RDLogger.DisableLog("rdApp.*")

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

#: Elementos aceitos. O Chemma às vezes devolve espécies válidas porém
#: impróprias para aula (iodetos exóticos, organometálicos) — ver §8.5 do plano.
ELEMENTOS_PERMITIDOS = {"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"}

#: Grupos funcionais reconhecidos, para o diff que alimenta a explicação.
GRUPOS_FUNCIONAIS: dict[str, str] = {
    "ácido carboxílico": "[CX3](=O)[OX2H1]",
    "éster": "[CX3](=O)[OX2H0][#6]",
    "amida": "[NX3][CX3](=[OX1])",
    "cetona": "[#6][CX3](=O)[#6]",
    "aldeído": "[CX3H1](=O)[#6]",
    "álcool": "[OX2H][CX4]",
    "fenol": "[OX2H]c",
    "amina primária": "[NX3;H2][CX4]",
    "amina secundária": "[NX3;H1]([CX4])[CX4]",
    "éter": "[OD2]([#6])[#6]",
    "nitrila": "[NX1]#[CX2]",
    "nitro": "[NX3](=O)=O",
    "sulfonamida": "[SX4](=[OX1])(=[OX1])[NX3]",
    "anel aromático": "c1ccccc1",
    "halogênio": "[F,Cl,Br,I]",
}

_GRUPOS_COMPILADOS = {
    nome: Chem.MolFromSmarts(smarts) for nome, smarts in GRUPOS_FUNCIONAIS.items()
}


class ErroQuimico(ValueError):
    """SMILES inválido ou molécula reprovada nos filtros."""


@dataclass
class Avaliacao:
    """Resultado da avaliação de um candidato gerado pelo Chemma."""

    smiles: Optional[str] = None
    aprovado: bool = False
    motivo: Optional[str] = None
    tanimoto: Optional[float] = None
    propriedades: dict = field(default_factory=dict)


def canonicalizar(smiles: str) -> str:
    """Devolve o SMILES canônico do RDKit.

    Passo obrigatório antes de montar qualquer prompt do Chemma: o PubChem
    devolve forma Kekulé maiúscula e o modelo foi treinado em canônico do
    RDKit (aromáticos minúsculos). Ver §8.3 do plano.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ErroQuimico(f"SMILES não parseável: {smiles!r}")
    return Chem.MolToSmiles(mol)


def propriedades(mol: Chem.Mol) -> dict:
    """Propriedades físico-químicas calculadas pelo RDKit."""
    return {
        "massa_molar": round(Descriptors.MolWt(mol), 2),
        "clogp": round(Crippen.MolLogP(mol), 2),
        "tpsa": round(Descriptors.TPSA(mol), 2),
        "qed": round(QED.qed(mol), 3),
        "doadores_h": Descriptors.NumHDonors(mol),
        "aceptores_h": Descriptors.NumHAcceptors(mol),
        "ligacoes_rotacionaveis": Descriptors.NumRotatableBonds(mol),
        "aneis_aromaticos": Descriptors.NumAromaticRings(mol),
        "formula": Chem.rdMolDescriptors.CalcMolFormula(mol),
    }


def propriedades_de_smiles(smiles: str) -> dict:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ErroQuimico(f"SMILES não parseável: {smiles!r}")
    return propriedades(mol)


def tanimoto(mol_a: Chem.Mol, mol_b: Chem.Mol) -> float:
    """Similaridade de Tanimoto sobre Morgan fingerprint (raio 2)."""
    return TanimotoSimilarity(_MORGAN.GetFingerprint(mol_a), _MORGAN.GetFingerprint(mol_b))


def _reprovar(mol: Chem.Mol, smiles_canon: str, canon_base: str) -> Optional[str]:
    """Aplica os filtros de adequação. Devolve o motivo da reprovação, ou None."""
    if "." in smiles_canon:
        return "sal ou mistura de componentes"
    if smiles_canon == canon_base:
        return "idêntica à molécula base"
    simbolos = {a.GetSymbol() for a in mol.GetAtoms()}
    proibidos = simbolos - ELEMENTOS_PERMITIDOS
    if proibidos:
        return f"elemento fora do escopo: {', '.join(sorted(proibidos))}"
    if mol.GetNumHeavyAtoms() < 3:
        return "fragmento pequeno demais"
    return None


def avaliar_candidato(bruto: str, mol_base: Chem.Mol) -> Avaliacao:
    """Limpa, valida e filtra um candidato bruto vindo do Chemma."""
    smiles = limpar_saida(bruto)

    if not smiles:
        return Avaliacao(motivo="geração vazia")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return Avaliacao(smiles=smiles, motivo="SMILES quimicamente inválido")

    canon = Chem.MolToSmiles(mol)
    motivo = _reprovar(mol, canon, Chem.MolToSmiles(mol_base))
    if motivo:
        return Avaliacao(smiles=canon, motivo=motivo)

    return Avaliacao(
        smiles=canon,
        aprovado=True,
        tanimoto=round(tanimoto(mol_base, mol), 3),
        propriedades=propriedades(mol),
    )


def escolher_melhor(
    avaliacoes: list[Avaliacao],
    similaridade_alvo: float,
    clogp_alvo: Optional[float] = None,
) -> Optional[Avaliacao]:
    """Escolhe o candidato aprovado mais próximo dos alvos pedidos.

    Pontua pela distância combinada até a similaridade e o cLogP desejados.
    """
    aprovados = [a for a in avaliacoes if a.aprovado]
    if not aprovados:
        return None

    def custo(a: Avaliacao) -> float:
        c = abs((a.tanimoto or 0.0) - similaridade_alvo)
        if clogp_alvo is not None:
            # cLogP varia numa escala maior; normaliza para pesar de forma comparável.
            c += abs(a.propriedades.get("clogp", 0.0) - clogp_alvo) / 5.0
        return c

    return min(aprovados, key=custo)


def diferencas_estruturais(smiles_base: str, smiles_gerado: str) -> dict:
    """Diff determinístico entre base e gerada.

    É o insumo factual do nó `explicar_resultado`: o LLM verbaliza isto,
    não deduz química por conta própria (§3.6 do plano).
    """
    base = Chem.MolFromSmiles(smiles_base)
    gerada = Chem.MolFromSmiles(smiles_gerado)
    if base is None or gerada is None:
        raise ErroQuimico("SMILES inválido no cálculo de diferenças")

    grupos_base = {
        nome for nome, patt in _GRUPOS_COMPILADOS.items()
        if patt is not None and base.HasSubstructMatch(patt)
    }
    grupos_gerada = {
        nome for nome, patt in _GRUPOS_COMPILADOS.items()
        if patt is not None and gerada.HasSubstructMatch(patt)
    }

    mcs = rdFMCS.FindMCS(
        [base, gerada],
        timeout=10,
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
    )

    props_base = propriedades(base)
    props_gerada = propriedades(gerada)
    deltas = {
        k: round(props_gerada[k] - props_base[k], 3)
        for k in ("massa_molar", "clogp", "tpsa", "qed")
    }

    return {
        "grupos_removidos": sorted(grupos_base - grupos_gerada),
        "grupos_adicionados": sorted(grupos_gerada - grupos_base),
        "grupos_mantidos": sorted(grupos_base & grupos_gerada),
        "nucleo_comum_smarts": mcs.smartsString if mcs.numAtoms else None,
        "atomos_em_comum": mcs.numAtoms,
        "atomos_base": base.GetNumHeavyAtoms(),
        "atomos_gerada": gerada.GetNumHeavyAtoms(),
        "tanimoto": round(tanimoto(base, gerada), 3),
        "propriedades_base": props_base,
        "propriedades_gerada": props_gerada,
        "deltas": deltas,
    }


def desenhar_2d(smiles: str, largura: int = 420, altura: int = 320) -> str:
    """Renderiza a estrutura 2D e devolve um data URI pronto para o Streamlit."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ErroQuimico(f"SMILES não parseável: {smiles!r}")

    try:
        desenhista = rdMolDraw2D.MolDraw2DCairo(largura, altura)
        rdMolDraw2D.PrepareAndDrawMolecule(desenhista, mol)
        desenhista.FinishDrawing()
        png = desenhista.GetDrawingText()
        return "data:image/png;base64," + base64.b64encode(png).decode()
    except Exception:  # Cairo ausente — cai para SVG, que o Streamlit também exibe.
        desenhista = rdMolDraw2D.MolDraw2DSVG(largura, altura)
        rdMolDraw2D.PrepareAndDrawMolecule(desenhista, mol)
        desenhista.FinishDrawing()
        svg = desenhista.GetDrawingText()
        return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
