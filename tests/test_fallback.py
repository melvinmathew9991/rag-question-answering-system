"""The local-model fallback: used only when the main model is unavailable after its retries."""
import pytest

from rag_qa.config import Config, config_from_env
from rag_qa.generate import (
    FallbackProvider,
    GeminiProvider,
    LLMServiceError,
    LLMUnavailableError,
    OllamaProvider,
    RetryableError,
    generate_answer,
    make_answer_provider,
)
from rag_qa.pipeline import OUT_OF_SCOPE_MESSAGE, UNAVAILABLE_MESSAGE, RAGPipeline

from .conftest import ScriptedProvider
from .test_pipeline import HITS, KEYS, reply

QUESTION = ("Why does pressure increase with depth?", 11, "physics")
DOWN = [RetryableError("Gemini error 429")] * 3   # first try plus two retries


def scripted(name, model, *replies):
    provider = ScriptedProvider(*replies)
    provider.name, provider.model = name, model
    return provider


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def make_pipeline(config, store, monkeypatch):
    def build(primary_replies, fallback_replies, cooldown=300.0):
        provider = FallbackProvider(scripted("gemini", "flash", *primary_replies),
                                    scripted("ollama", "llama", *fallback_replies),
                                    cooldown=cooldown)
        provider.clock = Clock()
        pipeline = RAGPipeline(config, store=store, provider=provider)
        monkeypatch.setattr(pipeline, "search", lambda *args, **kwargs: (list(HITS), list(HITS)))
        return pipeline
    return build


def test_unavailable_primary_falls_back(make_pipeline):
    pipeline = make_pipeline(DOWN, [reply(answer="From the local model.")])
    response = pipeline.ask_question(*QUESTION)
    assert list(response) == KEYS   # same structure as v1
    assert response["status"] == "success" and response["answer"] == "From the local model."
    assert pipeline.answered_by == "ollama:llama"
    assert [c.label for c in pipeline.provider.calls] == ["gemini:flash"] * 3 + ["ollama:llama"]
    assert pipeline.provider.fallbacks == 1


def test_primary_answer_is_labelled(make_pipeline):
    pipeline = make_pipeline([reply()], [])
    assert pipeline.ask_question(*QUESTION)["status"] == "success"
    assert pipeline.answered_by == "gemini:flash" and pipeline.provider.fallbacks == 0


def test_primary_refusal_is_not_sent_to_fallback(make_pipeline):
    pipeline = make_pipeline([reply(answerable=False, answer="", used=())], [reply()])
    response = pipeline.ask_question(*QUESTION)
    assert response["status"] == "out_of_scope" and response["answer"] == OUT_OF_SCOPE_MESSAGE
    assert pipeline.provider.fallback.prompts == []


def test_permanent_error_is_not_sent_to_fallback(make_pipeline):
    pipeline = make_pipeline([LLMServiceError("Gemini error 400")], [reply()])
    response = pipeline.ask_question(*QUESTION)
    assert response["status"] == "error" and response["answer"] == UNAVAILABLE_MESSAGE
    assert pipeline.provider.fallback.prompts == [] and pipeline.answered_by is None


def test_both_unavailable_reports_an_error(make_pipeline):
    pipeline = make_pipeline(DOWN, [RetryableError("Ollama not reachable")] * 3)
    response = pipeline.ask_question(*QUESTION)
    assert list(response) == KEYS
    assert response["status"] == "error" and response["answer"] == UNAVAILABLE_MESSAGE
    assert pipeline.answered_by is None


def test_cooldown_skips_primary_then_tries_it_again(make_pipeline):
    pipeline = make_pipeline([*DOWN, reply(answer="Gemini is back.")],
                             [reply(answer="Local 1."), reply(answer="Local 2.")], cooldown=300)
    provider = pipeline.provider
    assert pipeline.ask_question(*QUESTION)["answer"] == "Local 1."
    provider.clock.now += 299   # still cooling down: no new Gemini calls
    assert pipeline.ask_question(*QUESTION)["answer"] == "Local 2."
    assert len(provider.primary.prompts) == 3
    provider.clock.now += 2     # cooldown over: Gemini is tried again
    assert pipeline.ask_question(*QUESTION)["answer"] == "Gemini is back."
    assert pipeline.answered_by == "gemini:flash"


def test_exhausted_retries_raise_unavailable():
    with pytest.raises(LLMUnavailableError):
        generate_answer(scripted("gemini", "flash", *DOWN), "p")
    both_down = FallbackProvider(scripted("gemini", "flash", *DOWN),
                                 scripted("ollama", "llama", *DOWN))
    with pytest.raises(LLMUnavailableError, match="fallback"):
        generate_answer(both_down, "p")


def test_fallback_is_off_by_default(monkeypatch):
    monkeypatch.delenv("RAG_QA_FALLBACK", raising=False)
    monkeypatch.delenv("RAG_QA_PROVIDER", raising=False)
    assert isinstance(make_answer_provider(config_from_env()), GeminiProvider)
    assert isinstance(make_answer_provider(Config()), GeminiProvider)


def test_fallback_from_environment(monkeypatch):
    monkeypatch.delenv("RAG_QA_PROVIDER", raising=False)
    monkeypatch.delenv("RAG_QA_FALLBACK_MODEL", raising=False)
    monkeypatch.setenv("RAG_QA_FALLBACK", "ollama")
    provider = make_answer_provider(config_from_env())
    assert isinstance(provider, FallbackProvider)
    assert isinstance(provider.fallback, OllamaProvider) and provider.fallback.model == "llama3.1:8b"
    assert provider.calls is provider.primary.calls is provider.fallback.calls
    # Evaluation runs pass fallback_provider="" to measure one model only.
    assert config_from_env(fallback_provider="").fallback_provider is None


def test_fallback_model_defaults_to_the_local_model():
    provider = make_answer_provider(Config(fallback_provider="ollama"))
    assert isinstance(provider, FallbackProvider)
    assert provider.fallback.model == "llama3.1:8b"


def test_same_model_as_fallback_is_not_wrapped():
    config = Config(llm_provider="ollama", llm_model="llama3.1:8b", fallback_provider="ollama",
                    fallback_model="llama3.1:8b")
    assert isinstance(make_answer_provider(config), OllamaProvider)
