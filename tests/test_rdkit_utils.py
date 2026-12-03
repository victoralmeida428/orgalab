"""Testes das garantias químicas. Não precisam de Ollama nem de rede."""
from rdkit import Chem

import pytest

from chemma_tutor.tools import rdkit_utils as rq

ASPIRINA_PUBCHEM = "CC(=O)OC1=CC=CC=C1C(=O)O"   # forma Kekulé, como o PubChem devolve
ASPIRINA_CANONICA = "CC(=O)Oc1ccccc1C(=O)O"     # forma canônica do RDKit
IBUPROFENO_PUBCHEM = "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"


def test_canonicalizar_converte_forma_do_pubchem():
    """O achado §8.3: é esta conversão que faz o Chemma funcionar."""
    assert rq.canonicalizar(ASPIRINA_PUBCHEM) == ASPIRINA_CANONICA


def test_canonicalizar_e_idempotente():
    uma_vez = rq.canonicalizar(IBUPROFENO_PUBCHEM)
    assert rq.canonicalizar(uma_vez) == uma_vez


def test_canonicalizar_rejeita_smiles_invalido():
    with pytest.raises(rq.ErroQuimico):
        rq.canonicalizar("C1CC")


def test_propriedades_da_aspirina():
    props = rq.propriedades_de_smiles(ASPIRINA_CANONICA)
    assert props["formula"] == "C9H8O4"
    assert props["massa_molar"] == pytest.approx(180.16, abs=0.1)
    assert props["tpsa"] == pytest.approx(63.6, abs=0.1)


class TestFiltros:
    """Os filtros de §3.4: o que nunca deve chegar ao aluno."""

    base = Chem.MolFromSmiles(ASPIRINA_CANONICA)

    def test_rejeita_smiles_invalido(self):
        a = rq.avaliar_candidato("CCOC(=O)c1ccccc1C(=O)O.", self.base)
        assert not a.aprovado
        assert "inválido" in a.motivo

    def test_rejeita_sal_multicomponente(self):
        a = rq.avaliar_candidato("Cl.NCC(=O)Oc1ccccc1C(=O)O", self.base)
        assert not a.aprovado
        assert "sal" in a.motivo

    def test_rejeita_molecula_identica_a_base(self):
        """Falha silenciosa: passaria na validação sem alterar nada."""
        a = rq.avaliar_candidato(ASPIRINA_PUBCHEM, self.base)
        assert not a.aprovado
        assert "idêntica" in a.motivo

    def test_rejeita_elemento_fora_do_escopo(self):
        a = rq.avaliar_candidato("[Si](C)(C)(C)Oc1ccccc1C(=O)O", self.base)
        assert not a.aprovado
        assert "Si" in a.motivo

    def test_aprova_derivado_legitimo(self):
        a = rq.avaliar_candidato("COC(=O)c1ccccc1OC(C)=O", self.base)
        assert a.aprovado
        assert 0 < a.tanimoto < 1
        assert a.propriedades["formula"]

    def test_limpa_tags_vazadas(self):
        a = rq.avaliar_candidato("COC(=O)c1ccccc1OC(C)=O[END_SMILES][SAS]2.1", self.base)
        assert a.aprovado
        assert a.smiles == "COC(=O)c1ccccc1OC(C)=O"


def test_escolher_melhor_prefere_alvo_de_similaridade():
    avaliacoes = [
        rq.Avaliacao(smiles="A", aprovado=True, tanimoto=0.30, propriedades={"clogp": 1.0}),
        rq.Avaliacao(smiles="B", aprovado=True, tanimoto=0.68, propriedades={"clogp": 1.0}),
        rq.Avaliacao(smiles="C", aprovado=False, tanimoto=0.99, propriedades={}),
    ]
    melhor = rq.escolher_melhor(avaliacoes, similaridade_alvo=0.70)
    assert melhor.smiles == "B"


def test_escolher_melhor_sem_aprovados():
    assert rq.escolher_melhor([rq.Avaliacao(motivo="x")], similaridade_alvo=0.7) is None


def test_diferencas_estruturais_detecta_troca_de_grupo():
    """Aspirina (ácido carboxílico) -> éster metílico correspondente."""
    d = rq.diferencas_estruturais(ASPIRINA_CANONICA, "COC(=O)c1ccccc1OC(C)=O")
    assert "éster" in d["grupos_mantidos"] or "éster" in d["grupos_adicionados"]
    assert "ácido carboxílico" in d["grupos_removidos"]
    assert d["nucleo_comum_smarts"]
    assert "clogp" in d["deltas"]


def test_desenhar_2d_devolve_data_uri():
    uri = rq.desenhar_2d(ASPIRINA_CANONICA)
    assert uri.startswith("data:image/")
    assert "base64," in uri
