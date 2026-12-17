"""The Streamlit page, run headless against a fake API (skipped when Streamlit is not installed)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
import requests  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
DOCUMENTS = [
    {"document": "fluids.pdf", "class_id": 11, "subject": "physics", "chapter": "Fluids",
     "chunks": 40, "pages": 20},
    {"document": "pressure.pdf", "class_id": 8, "subject": "science", "chapter": "Pressure",
     "chunks": 30, "pages": 15},
]
ANSWER = {"question": "q", "answer": "Pressure grows with depth.", "status": "success",
          "sources": [{"document": "fluids.pdf", "page": 4, "relevance_score": 0.8}],
          "answered_by": "gemini:test-model"}


class FakeResponse:
    def __init__(self, body, status=200):
        self.body, self.status_code, self.text = body, status, str(body)

    def json(self):
        return self.body


def fake_api(calls, ask_body=ANSWER):
    def request(method, url, timeout=None, **kwargs):
        path = url.split("8000", 1)[1]
        calls.append((method, path, kwargs.get("json")))
        if path == "/health":
            return FakeResponse({"status": "ok", "chunks": 70, "documents": 2,
                                 "llm": "gemini:test-model", "fallback": None})
        if path == "/documents" and method == "GET":
            return FakeResponse(DOCUMENTS)
        if path == "/ask":
            return FakeResponse(ask_body)
        return FakeResponse({"detail": "not found"}, 404)
    return request


def test_page_lists_classes_and_shows_an_answer(monkeypatch):
    calls = []
    monkeypatch.setattr(requests, "request", fake_api(calls))
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert "70 chunks from 2 documents" in at.sidebar.success[0].value
    assert at.sidebar.selectbox[0].value == 11 and at.sidebar.selectbox[1].value == "physics"

    at.chat_input[0].set_value("Why does pressure increase with depth?").run()
    assert not at.exception
    sent = [body for method, path, body in calls if path == "/ask"]
    assert sent == [{"question": "Why does pressure increase with depth?", "class_id": 11,
                     "subject": "physics"}]
    text = [m.value for m in at.markdown]
    assert "Pressure grows with depth." in text
    assert any("fluids.pdf" in t and "page 4" in t for t in text)
    assert any("gemini:test-model" in c.value for c in at.caption)


def test_page_reports_an_unreachable_api(monkeypatch):
    def down(*args, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests, "request", down)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert "not reachable" in at.sidebar.error[0].value
