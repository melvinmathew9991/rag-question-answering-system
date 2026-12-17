"""The HTTP API, with the fake embedder and a scripted LLM: no network, key or model needed."""
import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from rag_qa import api  # noqa: E402
from rag_qa.config import DocMeta  # noqa: E402
from rag_qa.pipeline import OUT_OF_SCOPE_MESSAGE, RAGPipeline  # noqa: E402

from .conftest import ScriptedProvider  # noqa: E402

ANSWER = json.dumps({"answerable": True, "answer": "Pressure grows with depth.",
                     "used_context": [1]})
TEXT = "Pressure in a liquid increases with depth below the surface of the liquid."


@pytest.fixture
def client(config, store, tmp_path):
    folder = tmp_path / "seed"
    folder.mkdir()
    (folder / "fluids.txt").write_text(TEXT, encoding="utf-8")
    pipeline = RAGPipeline(config, store=store, provider=ScriptedProvider(ANSWER, ANSWER))
    pipeline.ingest(folder / "fluids.txt", DocMeta("fluids.txt", 11, "physics", "Fluids"))
    pipeline.config = config = config.__class__(**{**config.__dict__, "score_threshold": 0.3})
    store.config = config
    api.app.dependency_overrides[api.get_pipeline] = lambda: pipeline
    with TestClient(api.app) as test_client:
        test_client.pipeline = pipeline
        yield test_client
    api.app.dependency_overrides.clear()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["chunks"] == 1 and body["documents"] == 1
    assert body["llm"].startswith("gemini:") and body["fallback"] is None


def test_ask_answers_with_sources_and_model(client):
    response = client.post("/ask", json={"question": "How does pressure change with depth?",
                                         "class_id": 11, "subject": "Physics"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success" and body["answer"] == "Pressure grows with depth."
    assert body["sources"] == [{"document": "fluids.txt", "page": None,
                                "relevance_score": body["sources"][0]["relevance_score"]}]
    assert body["answered_by"] == "scripted:scripted"


def test_ask_refuses_for_other_classes(client):
    body = client.post("/ask", json={"question": "How does pressure change with depth?",
                                     "class_id": 8, "subject": "science"}).json()
    assert body["status"] == "out_of_scope" and body["answer"] == OUT_OF_SCOPE_MESSAGE
    assert body["sources"] == [] and body["answered_by"] is None


@pytest.mark.parametrize("payload", [
    {"question": "", "class_id": 11, "subject": "physics"},
    {"question": "x" * 1001, "class_id": 11, "subject": "physics"},
    {"question": "Why?", "class_id": 13, "subject": "physics"},
    {"question": "Why?", "class_id": 11},
])
def test_ask_rejects_bad_requests(client, payload):
    assert client.post("/ask", json=payload).status_code == 422


def test_documents_upload_list_and_delete(client):
    files = {"file": ("../../notes on gravity.txt", b"Gravity pulls bodies towards each other.",
                      "text/plain")}
    form = {"class_id": "11", "subject": "physics", "chapter": "Gravitation"}
    response = client.post("/documents", files=files, data=form)
    assert response.status_code == 200
    assert response.json()["document"] == "notes_on_gravity.txt"   # path parts removed
    assert response.json()["status"] == "added"
    saved = client.pipeline.config.data_dir / "uploads" / "notes_on_gravity.txt"
    assert saved.exists()

    listed = {d["document"]: d for d in client.get("/documents").json()}
    assert set(listed) == {"fluids.txt", "notes_on_gravity.txt"}
    assert listed["notes_on_gravity.txt"]["chapter"] == "Gravitation"

    gone = client.delete("/documents/notes_on_gravity.txt",
                         params={"class_id": 11, "subject": "physics"})
    assert gone.status_code == 200 and gone.json()["chunks_removed"] == 1
    assert [d["document"] for d in client.get("/documents").json()] == ["fluids.txt"]
    assert client.delete("/documents/notes_on_gravity.txt",
                         params={"class_id": 11, "subject": "physics"}).status_code == 404


def test_upload_rejects_unsupported_and_empty_files(client):
    form = {"class_id": "11", "subject": "physics", "chapter": "x"}
    bad = client.post("/documents", files={"file": ("slides.pptx", b"x", "application/zip")},
                      data=form)
    assert bad.status_code == 415
    empty = client.post("/documents", files={"file": ("empty.txt", b"", "text/plain")},
                        data=form)
    assert empty.status_code == 422


def test_upload_size_limit(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)
    form = {"class_id": "11", "subject": "physics", "chapter": "x"}
    response = client.post("/documents", files={"file": ("big.txt", b"x" * 11, "text/plain")},
                           data=form)
    assert response.status_code == 413
