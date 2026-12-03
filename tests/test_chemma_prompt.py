"""Testes do formato de prompt do Chemma.

A grafia aqui não é cosmética: as tags são tokens únicos do vocabulário
(ids 7..76). Qualquer desvio faz o modelo deixar de reconhecê-las (§8.2).
"""
import pytest

from chemma_tutor.tools.chemma import montar_prompt

ASPIRINA = "CC(=O)Oc1ccccc1C(=O)O"


def test_prompt_comeca_com_bos():
    assert montar_prompt(ASPIRINA, similaridade=0.7).startswith("<bos>")


def test_prompt_termina_com_start_smiles():
    assert montar_prompt(ASPIRINA, similaridade=0.7).endswith("[START_SMILES]")


def test_similar_tem_espaco_entre_smiles_e_valor():
    p = montar_prompt(ASPIRINA, similaridade=0.7)
    assert f"[SIMILAR]{ASPIRINA} 0.70[/SIMILAR]" in p


def test_similar_nao_tem_espaco_antes_do_fechamento():
    p = montar_prompt(ASPIRINA, similaridade=0.7)
    assert " [/SIMILAR]" not in p


def test_propriedade_formatada_com_duas_casas():
    p = montar_prompt(ASPIRINA, similaridade=0.7, clogp=1.5)
    assert "[CLOGP]1.50[/CLOGP]" in p


def test_ordem_propriedades_antes_de_similar():
    p = montar_prompt(ASPIRINA, similaridade=0.7, clogp=1.5)
    assert p.index("[CLOGP]") < p.index("[SIMILAR]") < p.index("[START_SMILES]")


def test_prompt_completo():
    assert montar_prompt(ASPIRINA, similaridade=0.7, clogp=1.5) == (
        f"<bos>[CLOGP]1.50[/CLOGP][SIMILAR]{ASPIRINA} 0.70[/SIMILAR][START_SMILES]"
    )


def test_propriedade_nula_e_ignorada():
    assert "[CLOGP]" not in montar_prompt(ASPIRINA, similaridade=0.7, clogp=None)


def test_propriedade_nao_suportada_falha_cedo():
    with pytest.raises(ValueError, match="não suportada"):
        montar_prompt(ASPIRINA, similaridade=0.7, lipinski=1.0)
