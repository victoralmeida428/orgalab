"""Testes da limpeza da saída bruta do Chemma.

Regressão: a primeira versão cortava no primeiro "[", o que destruía SMILES
válidos com notação atômica entre colchetes.
"""
import pytest

from chemma_tutor.tools.formato import limpar_saida


def test_corta_na_tag_de_fechamento():
    assert limpar_saida("CCO[END_SMILES]") == "CCO"


def test_corta_tags_de_propriedade_subsequentes():
    bruto = "COC(=O)c1ccccc1O[END_SMILES][SAS]2.10[/SAS][QED]0.65[/QED]"
    assert limpar_saida(bruto) == "COC(=O)c1ccccc1O"


def test_corta_token_especial():
    assert limpar_saida("CCO<eos>") == "CCO"


def test_corta_na_quebra_de_linha():
    assert limpar_saida("CCO\nlixo qualquer") == "CCO"


def test_remove_espacos():
    assert limpar_saida("  CCO  ") == "CCO"


@pytest.mark.parametrize(
    "smiles",
    [
        "c1cc[nH]c1",                       # pirrol
        "C[N+](C)(C)C",                     # amônio quaternário
        "CC(=O)[O-]",                       # carboxilato
        "N[C@@H](C)C(=O)O",                 # L-alanina, estereoquímica
        "[Si](C)(C)(C)O",                   # silício
        "[13CH4]",                          # isótopo
        "c1ccc2[nH]ccc2c1",                 # indol
    ],
)
def test_preserva_colchetes_de_atomo(smiles):
    """Colchetes de átomo não são tags e não podem ser cortados."""
    assert limpar_saida(smiles) == smiles


def test_preserva_colchetes_de_atomo_com_tag_no_fim():
    assert limpar_saida("c1cc[nH]c1[END_SMILES][SAS]2.10") == "c1cc[nH]c1"


def test_geracao_vazia():
    assert limpar_saida("[END_SMILES]") == ""
