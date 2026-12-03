"""Cliente do Chemma-2B via Ollama /api/generate com raw: True.

O formato de prompt aqui é o do treino do modelo e foi verificado no spike
(§8.2 e §8.3 do plano). Três detalhes não são negociáveis:

1. O prompt começa com `<bos>`.
2. As tags são tokens únicos do vocabulário — a grafia tem que ser exata.
3. O SMILES de referência precisa estar canonicalizado pelo RDKit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import httpx

#: Tags de propriedade aceitas pelo modelo (ids 7..76 do vocabulário).
TAGS_SUPORTADAS = {
    "clogp": "CLOGP",
    "qed": "QED",
    "sas": "SAS",
    "tpsa": "TPSA",
    "weight": "WEIGHT",
    "ringcount": "RINGCOUNT",
    "formula": "FORMULA",
}


def montar_prompt(
    smiles_referencia: str,
    similaridade: Optional[float] = None,
    **propriedades_alvo: float,
) -> str:
    """Monta o prefixo estruturado que o Chemma espera.

    >>> montar_prompt("CC(=O)Oc1ccccc1C(=O)O", similaridade=0.7, clogp=1.5)
    '<bos>[CLOGP]1.50[/CLOGP][SIMILAR]CC(=O)Oc1ccccc1C(=O)O 0.70[/SIMILAR][START_SMILES]'
    """
    partes = ["<bos>"]

    for chave, valor in propriedades_alvo.items():
        if valor is None:
            continue
        tag = TAGS_SUPORTADAS.get(chave.lower())
        if tag is None:
            raise ValueError(f"Propriedade não suportada pelo Chemma: {chave!r}")
        partes.append(f"[{tag}]{valor:.2f}[/{tag}]")

    if similaridade is not None:
        # Espaço entre SMILES e valor; nenhum espaço antes da tag de fechamento.
        partes.append(f"[SIMILAR]{smiles_referencia} {similaridade:.2f}[/SIMILAR]")

    partes.append("[START_SMILES]")
    return "".join(partes)


class GeradorMolecular(Protocol):
    """Contrato do gerador, para permitir teste sem Ollama no ar."""

    def gerar_lote(self, prompt: str, n: int, temperatura: float) -> list[str]: ...


@dataclass
class ClienteChemma:
    """Cliente HTTP do Chemma-2B."""

    url_base: str = "http://localhost:11434"
    modelo: str = "chemma-2b-fix"
    keep_alive: str = "10m"
    timeout: float = 120.0

    def _gerar_um(self, prompt: str, temperatura: float, seed: int) -> str:
        corpo = {
            "model": self.modelo,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": temperatura,
                "num_predict": 96,
                "seed": seed,
                "stop": ["[END_SMILES]"],
            },
        }
        with httpx.Client(timeout=self.timeout) as cliente:
            resposta = cliente.post(f"{self.url_base}/api/generate", json=corpo)
            resposta.raise_for_status()
            return resposta.json().get("response", "")

    def gerar_lote(self, prompt: str, n: int = 12, temperatura: float = 1.0) -> list[str]:
        """Gera `n` candidatos variando a seed.

        Amostrar em lote e filtrar depois é o que funciona: o condicionamento
        de similaridade do modelo é fraco e insensível à temperatura (§8.4).
        """
        return [
            self._gerar_um(prompt, temperatura, seed=1000 + i)
            for i in range(n)
        ]

    def disponivel(self) -> bool:
        """Checa se o Ollama responde e o modelo está registrado."""
        try:
            with httpx.Client(timeout=5.0) as cliente:
                r = cliente.get(f"{self.url_base}/api/tags")
                r.raise_for_status()
                nomes = {m["name"].split(":")[0] for m in r.json().get("models", [])}
                return self.modelo.split(":")[0] in nomes
        except Exception:
            return False
