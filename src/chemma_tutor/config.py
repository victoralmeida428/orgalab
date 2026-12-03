"""Configuração lida do ambiente (.env)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Config:
    ollama_url: str = "http://localhost:11434"

    # Orquestrador: "ollama" (local) ou "deepseek" (API remota).
    provedor_orquestrador: str = "ollama"
    modelo_orquestrador: str = "llama3.2:3b"
    modelo_deepseek: str = "deepseek-flash"
    url_deepseek: str = "https://api.deepseek.com"
    timeout_orquestrador: float = 300.0

    # Especialista em química: sempre local.
    modelo_chemma: str = "chemma-2b-fix"

    n_candidatos: int = 12
    max_tentativas: int = 3
    temperatura: float = 1.0
    keep_alive: str = "10m"
    cache_dir: Path = Path(".cache")

    @classmethod
    def do_ambiente(cls) -> "Config":
        return cls(
            ollama_url=os.getenv("OLLAMA_URL", cls.ollama_url),
            provedor_orquestrador=os.getenv(
                "PROVEDOR_ORQUESTRADOR", cls.provedor_orquestrador
            ).lower(),
            modelo_orquestrador=os.getenv("MODELO_ORQUESTRADOR", cls.modelo_orquestrador),
            modelo_deepseek=os.getenv("MODELO_DEEPSEEK", cls.modelo_deepseek),
            url_deepseek=os.getenv("URL_DEEPSEEK", cls.url_deepseek),
            timeout_orquestrador=float(
                os.getenv("TIMEOUT_ORQUESTRADOR", cls.timeout_orquestrador)
            ),
            modelo_chemma=os.getenv("MODELO_CHEMMA", cls.modelo_chemma),
            n_candidatos=int(os.getenv("N_CANDIDATOS", cls.n_candidatos)),
            max_tentativas=int(os.getenv("MAX_TENTATIVAS", cls.max_tentativas)),
            temperatura=float(os.getenv("TEMPERATURA", cls.temperatura)),
            keep_alive=os.getenv("KEEP_ALIVE", cls.keep_alive),
            cache_dir=Path(os.getenv("CACHE_DIR", str(cls.cache_dir))),
        )

    @property
    def orquestrador_e_remoto(self) -> bool:
        return self.provedor_orquestrador == "deepseek"

    @property
    def descricao_orquestrador(self) -> str:
        return (
            f"DeepSeek · {self.modelo_deepseek}"
            if self.orquestrador_e_remoto
            else f"Ollama · {self.modelo_orquestrador}"
        )
