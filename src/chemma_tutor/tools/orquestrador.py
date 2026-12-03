"""Cliente do LLM orquestrador (linguagem natural e extração de intenção).

Dois provedores, mesma interface:

* **Ollama** — 100% local, como previsto na §1 do plano. Em CPU disputa
  processador com o Chemma, o que torna o nó de explicação lento.
* **DeepSeek** — API remota. Resolve a lentidão e melhora bastante o
  português das explicações, ao custo de exigir rede e chave de API.

O Chemma **não** é substituível: nenhum modelo de uso geral gera no formato
de tags dele. Só o orquestrador troca de provedor.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional, Protocol

import httpx

from ..state import IntencaoPedido


class Orquestrador(Protocol):
    """Contrato do orquestrador, para permitir teste sem rede."""

    def extrair_intencao(self, pedido: str) -> tuple[IntencaoPedido, Optional[str]]: ...

    def explicar(self, fatos: dict, nivel_turma: str) -> str: ...


# --------------------------------------------------------------------------
# Prompts compartilhados
# --------------------------------------------------------------------------

_REGRAS_EXTRACAO = """Você extrai parâmetros de pedidos de alunos de Química Orgânica.

Regras:
- `molecula_base` deve ser o nome da molécula EM INGLÊS (ex.: ibuprofen, aspirin).
- `clogp_alvo` só é preenchido se o aluno pedir mudança de lipofilicidade.
  Menos lipofílico = cLogP menor; mais lipofílico = cLogP maior.
- Se o aluno não especificar similaridade, use 0.70.
- `objetivo` resume o pedido em uma frase curta, em português."""

#: A DeepSeek exige a palavra "json" no prompt e um exemplo do formato;
#: ela não aceita JSON Schema estrito (só `{"type": "json_object"}`).
_EXEMPLO_JSON = """
Responda APENAS com um objeto json neste formato:

{"molecula_base": "ibuprofen", "similaridade_alvo": 0.7,
 "clogp_alvo": 2.0, "objetivo": "derivado menos lipofílico do ibuprofeno"}

Use null em `clogp_alvo` quando o aluno não pedir mudança de lipofilicidade."""

SISTEMA_EXTRACAO_OLLAMA = _REGRAS_EXTRACAO + "\n\nResponda APENAS com JSON no schema pedido."
SISTEMA_EXTRACAO_DEEPSEEK = _REGRAS_EXTRACAO + "\n" + _EXEMPLO_JSON

SISTEMA_EXPLICACAO = """Você é um professor de Química Orgânica explicando o resultado
de um exercício a um aluno.

REGRA ABSOLUTA: use somente os fatos fornecidos. Todos os valores numéricos e as
mudanças de grupo funcional já foram calculados por software especializado. Não
calcule, não estime e não invente nenhum dado estrutural ou de propriedade.

Não faça afirmações sobre atividade biológica, eficácia, segurança ou rota de
síntese — a molécula é um exercício estrutural, não um candidato a fármaco.

Escreva 2 a 4 parágrafos curtos, em português, conectando a mudança estrutural
ao efeito observado na propriedade."""


def _publico(nivel_turma: str) -> str:
    return (
        "turma de ensino técnico — linguagem acessível, evite formalismo"
        if nivel_turma == "tecnico"
        else "turma de ensino superior — pode usar terminologia técnica"
    )


def _mensagem_fallback(erro: Exception) -> str:
    return (
        f"Não consegui interpretar o pedido com segurança ({type(erro).__name__}). "
        "Confirme a molécula e o objetivo antes de continuar."
    )


# --------------------------------------------------------------------------
# Ollama (local)
# --------------------------------------------------------------------------


@dataclass
class ClienteOllama:
    url_base: str = "http://localhost:11434"
    modelo: str = "llama3.2:3b"
    keep_alive: str = "10m"
    timeout: float = 300.0

    def _chat(self, sistema: str, usuario: str, schema: Optional[dict] = None) -> str:
        corpo: dict = {
            "model": self.modelo,
            "messages": [
                {"role": "system", "content": sistema},
                {"role": "user", "content": usuario},
            ],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0.1 if schema else 0.6},
        }
        if schema is not None:
            corpo["format"] = schema
        with httpx.Client(timeout=self.timeout) as cliente:
            resposta = cliente.post(f"{self.url_base}/api/chat", json=corpo)
            resposta.raise_for_status()
            return resposta.json()["message"]["content"]

    def extrair_intencao(self, pedido: str) -> tuple[IntencaoPedido, Optional[str]]:
        try:
            bruto = self._chat(
                SISTEMA_EXTRACAO_OLLAMA, pedido, schema=IntencaoPedido.model_json_schema()
            )
            return IntencaoPedido.model_validate_json(bruto), None
        except Exception as erro:
            return (
                IntencaoPedido(molecula_base=pedido.strip(), objetivo=pedido.strip()),
                _mensagem_fallback(erro),
            )

    def explicar(self, fatos: dict, nivel_turma: str) -> str:
        usuario = (
            f"Público: {_publico(nivel_turma)}\n\n"
            f"Fatos calculados pelo RDKit (use apenas estes):\n{fatos}"
        )
        return self._chat(SISTEMA_EXPLICACAO, usuario)


# --------------------------------------------------------------------------
# DeepSeek (remoto, compatível com a API da OpenAI)
# --------------------------------------------------------------------------


class ChaveAusente(RuntimeError):
    """DEEPSEEK_API_KEY não está definida no ambiente."""


@dataclass
class ClienteDeepSeek:
    """Cliente da API da DeepSeek.

    A chave é lida do ambiente e nunca é registrada em log nem persistida.
    """

    api_key: Optional[str] = None
    url_base: str = "https://api.deepseek.com"
    modelo: str = "deepseek-flash"
    timeout: float = 120.0
    #: `thinking` fica ligado por padrão na DeepSeek, o que encarece e atrasa
    #: sem ganho para esta tarefa — e, em thinking mode, `temperature` é
    #: ignorada. Desligamos explicitamente.
    reasoning_effort: str = "none"

    def __post_init__(self) -> None:
        self.api_key = self.api_key or os.getenv("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise ChaveAusente(
                "Defina DEEPSEEK_API_KEY no .env para usar o provedor deepseek."
            )

    def _chat(
        self,
        sistema: str,
        usuario: str,
        json_mode: bool = False,
        max_tokens: int = 1024,
    ) -> str:
        corpo: dict = {
            "model": self.modelo,
            "messages": [
                {"role": "system", "content": sistema},
                {"role": "user", "content": usuario},
            ],
            "stream": False,
            "max_tokens": max_tokens,
            "temperature": 0.1 if json_mode else 0.6,
            "reasoning_effort": self.reasoning_effort,
        }
        if json_mode:
            corpo["response_format"] = {"type": "json_object"}

        with httpx.Client(timeout=self.timeout) as cliente:
            resposta = cliente.post(
                f"{self.url_base}/chat/completions",
                json=corpo,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
            resposta.raise_for_status()
            return resposta.json()["choices"][0]["message"]["content"]

    def extrair_intencao(self, pedido: str) -> tuple[IntencaoPedido, Optional[str]]:
        try:
            bruto = self._chat(SISTEMA_EXTRACAO_DEEPSEEK, pedido, json_mode=True)
            # Quando a saída não é JSON reconhecível, a DeepSeek devolve o
            # conteúdo preenchido só com espaços, mesmo com finish_reason "stop".
            if not bruto or not bruto.strip():
                raise ValueError("resposta vazia (JSON não reconhecido pela API)")
            return IntencaoPedido.model_validate(json.loads(bruto)), None
        except Exception as erro:
            return (
                IntencaoPedido(molecula_base=pedido.strip(), objetivo=pedido.strip()),
                _mensagem_fallback(erro),
            )

    def explicar(self, fatos: dict, nivel_turma: str) -> str:
        usuario = (
            f"Público: {_publico(nivel_turma)}\n\n"
            f"Fatos calculados pelo RDKit (use apenas estes):\n{fatos}"
        )
        return self._chat(SISTEMA_EXPLICACAO, usuario, max_tokens=1500)


# --------------------------------------------------------------------------
# Fábrica
# --------------------------------------------------------------------------

PROVEDORES = ("ollama", "deepseek")


def criar_orquestrador(config) -> Orquestrador:
    """Instancia o orquestrador conforme `PROVEDOR_ORQUESTRADOR`."""
    provedor = (config.provedor_orquestrador or "ollama").lower()
    if provedor == "ollama":
        return ClienteOllama(
            url_base=config.ollama_url,
            modelo=config.modelo_orquestrador,
            keep_alive=config.keep_alive,
            timeout=config.timeout_orquestrador,
        )
    if provedor == "deepseek":
        return ClienteDeepSeek(
            modelo=config.modelo_deepseek,
            url_base=config.url_deepseek,
            timeout=config.timeout_orquestrador,
        )
    raise ValueError(
        f"Provedor desconhecido: {provedor!r}. Use um de {PROVEDORES}."
    )


#: Nome antigo, mantido para não quebrar importações existentes.
ClienteOrquestrador = ClienteOllama
