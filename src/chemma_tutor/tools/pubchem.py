"""Consulta determinística ao PubChem.

O SMILES nunca vem de um LLM: vem daqui. É a mitigação central contra
alucinação química na entrada do grafo (§7 do plano).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol

import httpx

BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

#: Nomes em português raramente resolvem no PubChem. Casos de aula mapeados.
TRADUCOES: dict[str, str] = {
    "ibuprofeno": "ibuprofen",
    "aspirina": "aspirin",
    "ácido acetilsalicílico": "aspirin",
    "acido acetilsalicilico": "aspirin",
    "paracetamol": "acetaminophen",
    "acetaminofeno": "acetaminophen",
    "cafeína": "caffeine",
    "cafeina": "caffeine",
    "dipirona": "metamizole",
    "metamizol": "metamizole",
    "morfina": "morphine",
    "penicilina": "penicillin G",
    "glicose": "glucose",
    "colesterol": "cholesterol",
    "ácido cítrico": "citric acid",
    "acido citrico": "citric acid",
    "benzeno": "benzene",
    "etanol": "ethanol",
    "naproxeno": "naproxen",
    "diclofenaco": "diclofenac",
}


class MoleculaNaoEncontrada(LookupError):
    """O PubChem não resolveu o nome informado."""


def traduzir(nome: str) -> str:
    """Normaliza o nome para a forma que o PubChem entende."""
    return TRADUCOES.get(nome.strip().lower(), nome.strip())


class BuscadorMolecular(Protocol):
    """Contrato do buscador, para permitir teste sem rede."""

    def buscar(self, nome: str) -> dict: ...


@dataclass
class ClientePubChem:
    """Cliente do PubChem com cache em disco e limitação de taxa."""

    cache_dir: Path = field(default_factory=lambda: Path(".cache"))
    timeout: float = 20.0
    intervalo_minimo: float = 0.25  # ~4 req/s; o limite do PubChem é 5 req/s.
    _ultimo_pedido: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _caminho_cache(self, nome: str) -> Path:
        seguro = "".join(c if c.isalnum() else "_" for c in nome.lower())
        return self.cache_dir / f"pubchem_{seguro}.json"

    def _respeitar_taxa(self) -> None:
        espera = self.intervalo_minimo - (time.monotonic() - self._ultimo_pedido)
        if espera > 0:
            time.sleep(espera)
        self._ultimo_pedido = time.monotonic()

    def buscar(self, nome: str) -> dict:
        """Resolve um nome para `{nome, cid, smiles, iupac}`.

        O SMILES devolvido é o do PubChem, **ainda não canonicalizado**.
        Quem consome deve passar por `rdkit_utils.canonicalizar` antes de
        montar qualquer prompt (§8.3 do plano).
        """
        consulta = traduzir(nome)
        cache = self._caminho_cache(consulta)
        if cache.exists():
            return json.loads(cache.read_text(encoding="utf-8"))

        self._respeitar_taxa()
        url = f"{BASE}/compound/name/{httpx.URL(consulta).path}/property/SMILES,IUPACName/JSON"
        with httpx.Client(timeout=self.timeout, follow_redirects=True) as cliente:
            resposta = cliente.get(url)
            if resposta.status_code == 404:
                raise MoleculaNaoEncontrada(
                    f"PubChem não encontrou {nome!r} (consultado como {consulta!r})"
                )
            resposta.raise_for_status()
            dados = resposta.json()

        try:
            prop = dados["PropertyTable"]["Properties"][0]
        except (KeyError, IndexError) as erro:
            raise MoleculaNaoEncontrada(f"Resposta inesperada do PubChem para {nome!r}") from erro

        smiles = prop.get("SMILES") or prop.get("CanonicalSMILES")
        if not smiles:
            raise MoleculaNaoEncontrada(f"PubChem não devolveu SMILES para {nome!r}")

        resultado = {
            "nome_consultado": consulta,
            "nome_original": nome,
            "cid": prop.get("CID"),
            "smiles": smiles,
            "iupac": prop.get("IUPACName"),
        }
        cache.write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
        return resultado
