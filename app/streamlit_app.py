"""Streamlit front end for the RAG study tutor (Sprint 5, proof of concept).

Start the API first, then this page, from the project root:
    uvicorn rag_qa.api:app --port 8000
    streamlit run app/streamlit_app.py

The page talks to the API over HTTP (RAG_QA_API_URL, default http://localhost:8000).
"""
from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.getenv("RAG_QA_API_URL", "http://localhost:8000").rstrip("/")
STATUS_LABELS = {
    "success": ("Answered from the study materials", "green"),
    "out_of_scope": ("Not covered by the study materials", "orange"),
    "error": ("Service problem", "red"),
}


def api(method: str, path: str, timeout: float = 120, **kwargs):
    """Call the API; return (json, None) or (None, error message)."""
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=timeout, **kwargs)
    except requests.RequestException:
        return None, f"The API at {API_URL} is not reachable. Is it running?"
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        return None, f"{response.status_code}: {detail}"
    return response.json(), None


@st.cache_data(ttl=30, show_spinner=False)
def load_documents() -> tuple[list[dict] | None, str | None]:
    return api("GET", "/documents", timeout=30)


def show_answer(result: dict) -> None:
    label, colour = STATUS_LABELS.get(result["status"], (result["status"], "gray"))
    st.markdown(f":{colour}[**{label}**]")
    st.write(result["answer"])
    if result["sources"]:
        st.markdown("**Sources**")
        for source in result["sources"]:
            page = f"page {source['page']}" if source["page"] else "whole document"
            st.markdown(f"- `{source['document']}`, {page} "
                        f"(relevance {source['relevance_score']:.2f})")
    if result.get("answered_by"):
        st.caption(f"Answered by {result['answered_by']}")


st.set_page_config(page_title="Study tutor", page_icon="📘", layout="wide")
st.title("📘 Study tutor")
st.caption("Ask a question about your class's study materials. Answers come only from those "
           "materials, with the pages they are based on.")

# ---------------------------------------------------------------- sidebar: status and filters
with st.sidebar:
    st.header("Your class")
    health, health_error = api("GET", "/health", timeout=10)
    documents, documents_error = load_documents()
    documents = documents or []

    pairs = sorted({(d["class_id"], d["subject"]) for d in documents})
    classes = sorted({class_id for class_id, _ in pairs}) or [11]
    class_id = st.selectbox("Class", classes, index=len(classes) - 1)
    subjects = sorted({subject for c, subject in pairs if c == class_id}) or ["physics"]
    subject = st.selectbox("Subject", subjects, format_func=str.capitalize)

    chapters = [d for d in documents if d["class_id"] == class_id and d["subject"] == subject]
    if chapters:
        st.markdown("**Materials for this class**")
        for d in chapters:
            st.markdown(f"- {d['chapter']}")

    st.divider()
    if health:
        st.success(f"API connected: {health['chunks']} chunks from "
                   f"{health['documents']} documents")
        st.caption(f"Model: {health['llm']}"
                   + (f" (fallback {health['fallback']})" if health.get("fallback") else ""))
    else:
        st.error(health_error)

ask_tab, materials_tab = st.tabs(["Ask a question", "Study materials"])

# ---------------------------------------------------------------- ask
with ask_tab:
    if "history" not in st.session_state:
        st.session_state.history = []
    for turn in st.session_state.history:
        with st.chat_message("user"):
            st.write(turn["question"])
            st.caption(f"Class {turn['class_id']}, {turn['subject']}")
        with st.chat_message("assistant"):
            show_answer(turn["result"])

    question = st.chat_input(f"Ask about Class {class_id} {subject}...")
    if question:
        with st.chat_message("user"):
            st.write(question)
            st.caption(f"Class {class_id}, {subject}")
        with st.chat_message("assistant"), st.spinner("Searching the study materials..."):
            result, error = api("POST", "/ask", json={
                "question": question, "class_id": class_id, "subject": subject})
            if error:
                st.error(error)
            else:
                show_answer(result)
                st.session_state.history.append({"question": question, "class_id": class_id,
                                                 "subject": subject, "result": result})
    if st.session_state.history and st.button("Clear conversation"):
        st.session_state.history = []
        st.rerun()

# ---------------------------------------------------------------- materials
with materials_tab:
    st.subheader("Indexed materials")
    if documents_error:
        st.error(documents_error)
    elif documents:
        st.dataframe(
            [{"Class": d["class_id"], "Subject": d["subject"], "Chapter": d["chapter"],
              "File": d["document"], "Pages": d["pages"], "Chunks": d["chunks"]}
             for d in documents],
            hide_index=True, width="stretch")
    else:
        st.info("No materials indexed yet.")

    st.subheader("Add material (teachers)")
    with st.form("upload", clear_on_submit=True):
        upload = st.file_uploader("PDF, DOCX or TXT file", type=["pdf", "docx", "txt"])
        col1, col2, col3 = st.columns(3)
        new_class = col1.number_input("Class", min_value=1, max_value=12, value=int(class_id))
        new_subject = col2.text_input("Subject", value=subject)
        new_chapter = col3.text_input("Chapter")
        if st.form_submit_button("Upload and index"):
            if not upload or not new_subject.strip() or not new_chapter.strip():
                st.warning("Choose a file and fill in the subject and chapter.")
            else:
                with st.spinner(f"Indexing {upload.name}..."):
                    result, error = api(
                        "POST", "/documents", timeout=600,
                        files={"file": (upload.name, upload.getvalue())},
                        data={"class_id": int(new_class), "subject": new_subject.strip(),
                              "chapter": new_chapter.strip()})
                if error:
                    st.error(error)
                else:
                    st.success(f"{result['document']}: {result['status']} "
                               f"({result['chunks']} chunks). {result['detail']}")
                    load_documents.clear()

    if documents:
        st.subheader("Remove material")
        labels = {f"Class {d['class_id']} {d['subject']}: {d['document']}": d for d in documents}
        choice = st.selectbox("Document", list(labels))
        if st.button("Remove from the index"):
            d = labels[choice]
            result, error = api("DELETE", f"/documents/{d['document']}", timeout=60,
                                params={"class_id": d["class_id"], "subject": d["subject"]})
            if error:
                st.error(error)
            else:
                st.success(f"Removed {result['document']} ({result['chunks_removed']} chunks).")
                load_documents.clear()
                st.rerun()
