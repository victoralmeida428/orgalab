"""Testes dos provedores de orquestrador, sem rede (httpx.MockTransport)."""
import json

import httpx
import pytest

from chemma_tutor.config import Config
from chemma_tutor.tools import orquestrador as orq


def _cliente_deepseek_falso(manipulador, **kwargs):
    """Monta um ClienteDeepSeek cujo POST é interceptado."""
    cliente = orq.ClienteDeepSeek(api_key="chave-de-teste", **kwargs)
    transporte = httpx.MockTransport(manipulador)

    def _chat_interceptado(sistema, usuario, json_mode=False, max_tokens=1024):
        corpo = {
            "model": cliente.modelo,
            "messages": [
                {"role": "system", "content": sistema},
                {"role": "user", "content": usuario},
            ],
            "temperature": 0.1 if json_mode else 0.6,
            "reasoning_effort": cliente.reasoning_effort,
            "max_tokens": max_tokens,
        }
        if json_mode:
            corpo["response_format"] = {"type": "json_object"}
        with httpx.Client(transport=transporte) as c:
            r = c.post(
                f"{cliente.url_base}/chat/completions",
                json=corpo,
                headers={"Authorization": f"Bearer {cliente.api_key}"},
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]

    cliente._chat = _chat_interceptado  # type: ignore[method-assign]
    return cliente


def _resposta(conteudo: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": conteudo}}]})


class TestDeepSeek:
    def test_exige_chave_de_api(self, monkeypatch):
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        with pytest.raises(orq.ChaveAusente):
            orq.ClienteDeepSeek()

    def test_le_chave_do_ambiente(self, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "do-ambiente")
        assert orq.ClienteDeepSeek().api_key == "do-ambiente"

    def test_extrai_intencao(self):
        def manipulador(request):
            return _resposta(json.dumps({
                "molecula_base": "ibuprofen",
                "similaridade_alvo": 0.7,
                "clogp_alvo": 2.0,
                "objetivo": "derivado menos lipofílico",
            }))

        cliente = _cliente_deepseek_falso(manipulador)
        intencao, aviso = cliente.extrair_intencao("ibuprofeno menos lipofílico")
        assert aviso is None
        assert intencao.molecula_base == "ibuprofen"
        assert intencao.clogp_alvo == 2.0

    def test_resposta_so_com_espacos_cai_no_fallback(self):
        """A DeepSeek devolve espaços quando não reconhece o JSON."""
        cliente = _cliente_deepseek_falso(lambda req: _resposta("     "))
        intencao, aviso = cliente.extrair_intencao("algo estranho")
        assert aviso is not None
        assert intencao.molecula_base == "algo estranho"

    def test_json_malformado_cai_no_fallback(self):
        cliente = _cliente_deepseek_falso(lambda req: _resposta("{isso nao e json"))
        _, aviso = cliente.extrair_intencao("aspirina")
        assert aviso is not None

    def test_envia_response_format_e_desliga_thinking(self):
        capturado = {}

        def manipulador(request):
            capturado.update(json.loads(request.content))
            return _resposta(json.dumps({"molecula_base": "aspirin"}))

        _cliente_deepseek_falso(manipulador).extrair_intencao("aspirina")
        assert capturado["response_format"] == {"type": "json_object"}
        # Em thinking mode a DeepSeek ignora `temperature`; desligamos.
        assert capturado["reasoning_effort"] == "none"

    def test_prompt_de_extracao_contem_a_palavra_json(self):
        """Exigência explícita da documentação do JSON mode."""
        assert "json" in orq.SISTEMA_EXTRACAO_DEEPSEEK.lower()

    def test_explicar_usa_os_fatos(self):
        capturado = {}

        def manipulador(request):
            capturado.update(json.loads(request.content))
            return _resposta("Explicação didática.")

        cliente = _cliente_deepseek_falso(manipulador)
        texto = cliente.explicar({"deltas": {"clogp": -1.3}}, "tecnico")
        assert texto == "Explicação didática."
        assert "clogp" in capturado["messages"][1]["content"]
        assert "response_format" not in capturado


class TestFabrica:
    def test_ollama_por_padrao(self):
        cliente = orq.criar_orquestrador(Config())
        assert isinstance(cliente, orq.ClienteOllama)

    def test_deepseek_quando_configurado(self, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "x")
        cliente = orq.criar_orquestrador(Config(provedor_orquestrador="deepseek"))
        assert isinstance(cliente, orq.ClienteDeepSeek)

    def test_provedor_desconhecido_falha_cedo(self):
        with pytest.raises(ValueError, match="Provedor desconhecido"):
            orq.criar_orquestrador(Config(provedor_orquestrador="gpt5"))

    def test_timeout_propagado(self):
        cliente = orq.criar_orquestrador(Config(timeout_orquestrador=42.0))
        assert cliente.timeout == 42.0


class TestConfig:
    def test_descricao_local(self):
        assert "Ollama" in Config().descricao_orquestrador

    def test_descricao_remota(self):
        cfg = Config(provedor_orquestrador="deepseek")
        assert "DeepSeek" in cfg.descricao_orquestrador
        assert cfg.orquestrador_e_remoto
