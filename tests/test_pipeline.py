import json

import pytest

from rag_qa.generate import LLMServiceError
from rag_qa.pipeline import (
    OUT_OF_SCOPE_MESSAGE,
    UNAVAILABLE_MESSAGE,
    OutOfScopeError,
    RAGPipeline,
    collect_sources,
)
from rag_qa.retrieve import Hit

from .conftest import ScriptedProvider

HITS = [
    Hit("Pressure increases with depth.", "fluids.pdf", 4, "Fluids", 0.91),
    Hit("P = Pa + rho g h.", "fluids.pdf", 4, "Fluids", 0.85),
    Hit("Gauge pressure is P - Pa.", "fluids.pdf", 20, "Fluids", 0.80),
    Hit("Pressure is force per area.", "notes.docx", -1, "Notes", 0.75),
]
KEYS = ["question", "answer", "sources", "status"]


def reply(answerable=True, answer="Pressure grows with depth.", used=(1,)):
    return json.dumps({"answerable": answerable, "answer": answer, "used_context": list(used)})


@pytest.fixture
def make_pipeline(config, store, monkeypatch):
    def build(*replies, hits=HITS):
        pipeline = RAGPipeline(config, store=store, provider=ScriptedProvider(*replies))
        monkeypatch.setattr(pipeline, "search", lambda *args, **kwargs: (list(hits), list(hits)))
        return pipeline
    return build


def test_success_response_shape_and_sources(make_pipeline):
    pipeline = make_pipeline(reply(used=[2, 1, 4]))
    response = pipeline.ask_question("Why does pressure increase with depth?", 11, "physics")
    assert list(response) == KEYS and response["status"] == "success"
    assert response["sources"] == [
        {"document": "fluids.pdf", "page": 4, "relevance_score": 0.91},   # one entry per page
        {"document": "notes.docx", "page": None, "relevance_score": 0.75},   # DOCX: no page
    ]


def test_prompt_contains_numbered_context_and_question(make_pipeline):
    pipeline = make_pipeline(reply())
    pipeline.ask_question("Why?", 11, "physics")
    prompt = pipeline.provider.prompts[0]
    assert prompt.startswith("Student: Class 11, physics")
    assert "[1] (Chapter: Fluids)\nPressure increases with depth." in prompt
    assert prompt.endswith("<question>\nWhy?\n</question>")


def test_no_material_is_out_of_scope(make_pipeline):
    pipeline = make_pipeline(hits=[])
    response = pipeline.ask_question("Anything?", 12, "biology")
    assert response == {"question": "Anything?", "answer": OUT_OF_SCOPE_MESSAGE,
                        "sources": [], "status": "out_of_scope"}


def test_low_score_is_refused_before_any_llm_call(make_pipeline):
    pipeline = make_pipeline(hits=[Hit("Biryani recipe", "x.pdf", 1, "x", 0.40)])
    with pytest.raises(OutOfScopeError, match="below"):
        pipeline.answer_from_materials("How do I cook biryani?", 11, "physics")
    assert pipeline.provider.prompts == []


@pytest.mark.parametrize("llm_reply", [
    reply(answerable=False, answer="", used=[]),
    reply(answerable=True, answer="   ", used=[1]),
    reply(answerable=True, used=[]),          # cites nothing
    reply(answerable=True, used=[9]),         # cites a number that does not exist
])
def test_llm_refusals_become_out_of_scope(make_pipeline, llm_reply):
    response = make_pipeline(llm_reply).ask_question("Q?", 11, "physics")
    assert response["status"] == "out_of_scope" and response["sources"] == []


def test_service_failure_becomes_error_status(make_pipeline):
    pipeline = make_pipeline(LLMServiceError("down"))
    response = pipeline.ask_question("Q?", 11, "physics")
    assert response["status"] == "error" and response["answer"] == UNAVAILABLE_MESSAGE
    assert list(response) == KEYS


@pytest.mark.parametrize("question, class_id, subject, message", [
    ("", 11, "physics", "Please enter a question."),
    ("   ", 11, "physics", "Please enter a question."),
    (None, 11, "physics", "Please enter a question."),
    ("Q?", "eleven", "physics", "Please give a valid class and subject."),
    ("Q?", 11, "  ", "Please give a valid class and subject."),
    ("Q?", 11, None, "Please give a valid class and subject."),
])
def test_invalid_input(make_pipeline, question, class_id, subject, message):
    response = make_pipeline().ask_question(question, class_id, subject)
    assert response["status"] == "error" and response["answer"] == message


def test_collect_sources_ignores_bad_numbers():
    assert collect_sources(HITS, [0, -1, 99]) == []
    assert collect_sources(HITS, [3, 3])[0]["page"] == 20
