import io
import json
import urllib.error

import pytest
from pydantic import BaseModel

from rag_qa.config import Config, config_from_env
from rag_qa.generate import (
    SYSTEM_RULES,
    GeminiProvider,
    LLMAnswer,
    LLMServiceError,
    OllamaProvider,
    RetryableError,
    generate_answer,
    make_provider,
)

from .conftest import ScriptedProvider

GOOD = json.dumps({"answerable": True, "answer": "Yes.", "used_context": [1]})


def test_retry_then_success_records_every_call():
    provider = ScriptedProvider(RetryableError("429"), "not json", GOOD)
    answer = generate_answer(provider, "prompt")
    assert answer == LLMAnswer(answerable=True, answer="Yes.", used_context=[1])
    assert [c.ok for c in provider.calls] == [False, False, True]
    assert "valid JSON" in provider.calls[1].detail


def test_retries_are_limited():
    provider = ScriptedProvider(*[RetryableError("busy")] * 3)
    with pytest.raises(LLMServiceError):
        generate_answer(provider, "prompt")
    assert len(provider.calls) == 3   # first try plus two retries


def test_permanent_errors_are_not_retried():
    provider = ScriptedProvider(LLMServiceError("bad request"), GOOD)
    with pytest.raises(LLMServiceError):
        generate_answer(provider, "prompt")
    assert len(provider.prompts) == 1


def test_make_provider():
    assert isinstance(make_provider(Config()), GeminiProvider)
    ollama = make_provider(Config(), provider="ollama", model="qwen2.5:7b-instruct")
    assert isinstance(ollama, OllamaProvider) and ollama.model == "qwen2.5:7b-instruct"
    with pytest.raises(ValueError):
        make_provider(Config(), provider="gpt")


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("RAG_QA_PROVIDER", "ollama")
    monkeypatch.delenv("RAG_QA_MODEL", raising=False)
    assert config_from_env().llm_model == "llama3.1:8b"
    assert config_from_env(llm_model="qwen2.5:7b-instruct", top_k=3).top_k == 3


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_ollama_sends_schema_and_reads_usage(monkeypatch):
    sent = {}

    def fake_urlopen(request, timeout):
        sent.update(url=request.full_url, body=json.loads(request.data))
        reply = {"message": {"content": GOOD}, "prompt_eval_count": 120, "eval_count": 30}
        return FakeResponse(json.dumps(reply).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = OllamaProvider(model="llama3.1:8b", host="http://localhost:11434/")
    assert generate_answer(provider, "the prompt").answer == "Yes."
    assert sent["url"] == "http://localhost:11434/api/chat"
    assert sent["body"]["format"] == LLMAnswer.model_json_schema()
    assert sent["body"]["messages"][0] == {"role": "system", "content": SYSTEM_RULES}
    assert sent["body"]["options"]["temperature"] == 0
    assert (provider.calls[0].prompt_tokens, provider.calls[0].output_tokens) == (120, 30)


def test_ollama_missing_model_is_not_retried(monkeypatch):
    attempts = []

    def fake_urlopen(request, timeout):
        attempts.append(1)
        raise urllib.error.HTTPError(request.full_url, 404, "not found", None, None)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(LLMServiceError, match="not found"):
        generate_answer(OllamaProvider(model="missing"), "p")
    assert len(attempts) == 1


def test_ollama_not_running_is_retried_then_fails(monkeypatch):
    def fake_urlopen(request, timeout):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = OllamaProvider(model="llama3.1:8b", retry_waits=(0,))
    provider.sleep = lambda seconds: None
    with pytest.raises(LLMServiceError, match="not reachable"):
        generate_answer(provider, "p")
    assert len(provider.calls) == 2


class FakeModels:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.kwargs = []

    def generate_content(self, **kwargs):
        self.kwargs.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return type("R", (), {"text": outcome, "usage_metadata": None})()


def gemini_with(*outcomes):
    provider = GeminiProvider(model="gemini-test", retry_waits=(0,))
    provider.sleep = lambda seconds: None
    provider._client = type("C", (), {"models": FakeModels(*outcomes)})()
    return provider


def api_error(code):
    from google.genai import errors

    return errors.APIError(code, {"error": {"code": code, "message": "x", "status": "X"}})


def test_gemini_retries_rate_limits():
    provider = gemini_with(api_error(429), GOOD)
    assert generate_answer(provider, "p").answer == "Yes."
    settings = provider._client.models.kwargs[0]["config"]
    assert settings.temperature == 0 and settings.response_schema is LLMAnswer


def test_gemini_does_not_retry_bad_requests():
    provider = gemini_with(api_error(400), GOOD)
    with pytest.raises(LLMServiceError, match="400"):
        generate_answer(provider, "p")


def test_any_schema_can_be_requested():
    class Verdict(BaseModel):
        supported: bool

    provider = ScriptedProvider('{"supported": false}')
    assert provider.complete_json("rules", "p", Verdict) == Verdict(supported=False)


def test_gemini_without_a_key_fails_at_once_with_the_reason(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    provider = GeminiProvider(model="gemini-test")
    provider.sleep = lambda seconds: pytest.fail("a missing key must not be retried")
    with pytest.raises(LLMServiceError, match="GEMINI_API_KEY not found"):
        generate_answer(provider, "p")
