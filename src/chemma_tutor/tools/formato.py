"""Formato de fio do Chemma-2B: as tags e a limpeza da saída bruta.

As 70 tags ocupam os ids 7..76 do vocabulário (tokens `<unusedN>` do Gemma
reaproveitados pelo YerevaNN). A grafia precisa ser exata — ver §8.2 do plano.
"""
from __future__ import annotations

import re

#: Nomes das tags, sem colchetes e sem a barra de fechamento.
NOMES_TAGS: tuple[str, ...] = (
    "START_SMILES", "END_SMILES", "FORMULA", "SYNONYM", "RELATED", "SIMILAR",
    "PROPERTY", "SAS", "WEIGHT", "TPSA", "CLOGP", "QED", "NUMHDONORS",
    "NUMHACCEPTORS", "NUMHETEROATOMS", "NUMROTATABLEBONDS", "NOCOUNT",
    "NHOHCOUNT", "RINGCOUNT", "HEAVYATOMCOUNT", "FRACTIONCSP3",
    "NUMAROMATICRINGS", "NUMSATURATEDRINGS", "NUMAROMATICHETEROCYCLES",
    "NUMAROMATICCARBOCYCLES", "NUMSATURATEDHETEROCYCLES",
    "NUMSATURATEDCARBOCYCLES", "NUMALIPHATICRINGS",
    "NUMALIPHATICHETEROCYCLES", "NUMALIPHATICCARBOCYCLES", "IUPAC",
    "VAR_NAME", "VAR_DESC", "VAR_VAL", "ASSAY_NAME", "ASSAY_DESC",
)

#: Casa apenas as tags do Chemma — nunca colchetes de átomo do SMILES.
#:
#: Este recorte é a razão de este módulo existir. Cortar a saída no primeiro
#: "[" destruiria SMILES válidos: `[nH]` (pirrol), `[N+]`, `[O-]`, `[C@H]`,
#: `[Si]` e isótopos como `[13C]` são notação atômica legítima.
_TAG = re.compile(r"\[/?(?:" + "|".join(NOMES_TAGS) + r")\]")

#: Tokens especiais do Gemma que podem vazar no fim da geração.
_ESPECIAL = re.compile(r"<(?:bos|eos|pad|unk|start_of_turn|end_of_turn)>")


def limpar_saida(bruto: str) -> str:
    """Extrai o SMILES de uma geração bruta do Chemma.

    Corta na primeira tag do modelo, token especial ou quebra de linha,
    preservando os colchetes que fazem parte do SMILES.

    >>> limpar_saida("c1cc[nH]c1[END_SMILES][SAS]2.10[/SAS]")
    'c1cc[nH]c1'
    """
    texto = bruto.strip()
    for padrao in (_TAG, _ESPECIAL):
        casamento = padrao.search(texto)
        if casamento:
            texto = texto[: casamento.start()]
    return texto.split("\n")[0].strip()
