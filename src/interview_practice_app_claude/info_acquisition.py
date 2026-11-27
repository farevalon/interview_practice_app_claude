"""Information acquisition: document fields, PDF/DOCX/TXT extraction, candidate context and tab 1 UI."""
import io

import streamlit as st

import llm_api
from cost_tokens import AppError

DOC_FIELDS = {"jd": "Job Description", "gaps": "Topics Not an Exact Match", "cv": "CV", "motivation": "Motivation Letter"}
UPLOAD_FIELDS = ("jd", "cv", "motivation")
MAX_DOC_CHARS = 15_000  # per document, keeps prompts bounded


def extract_document(uploaded) -> str:
    name, data = uploaded.name.lower(), uploaded.getvalue()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages).strip()
    if name.endswith(".docx"):
        import docx
        d = docx.Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs] + [c.text for t in d.tables for row in t.rows for c in row.cells]
        return "\n".join(x for x in parts if x.strip())
    if name.endswith(".txt"):
        return data.decode("utf-8", errors="replace").strip()
    raise ValueError("Unsupported file type - use PDF, DOCX or TXT.")


def doc(key: str, limit: int = MAX_DOC_CHARS) -> str:
    return (st.session_state.get(f"{key}_text") or "").strip()[:limit]


def context() -> str:
    return "\n\n".join(f"### {label}\n{doc(k) or '(not provided)'}" for k, label in DOC_FIELDS.items())


def answers_text(questions) -> str:
    ss = st.session_state
    return "\n\n".join(f"Q: {q}\nA: {ss.get(f'ans_{qid}', '').strip()}"
                       for qid, q in questions if ss.get(f"ans_{qid}", "").strip())


# ---------------------------------------------------------------- callbacks (avoid widget-state errors)
def _extract_cb(field: str):
    """Runs before widgets are rebuilt, so writing the text-area key is safe."""
    ss = st.session_state
    file = ss.get(f"{field}_file")
    if file is None:
        ss[f"_msg_{field}"] = ("warning", "Upload a document first.")
        return
    try:
        text = extract_document(file)
        ss[f"{field}_text"] = text
        ss[f"_msg_{field}"] = (("success", f"Extracted {len(text):,} characters from {file.name} - edit below if needed.")
                               if text else ("warning", "No text found (scanned PDF?). Paste the text manually."))
    except Exception as e:  # corrupt or unsupported files
        ss[f"_msg_{field}"] = ("error", f"Extraction failed: {e}")


def _clear_cb(field: str):
    st.session_state[f"{field}_text"] = ""


def render_info_tab():
    ss = st.session_state
    for f, label in DOC_FIELDS.items():
        with st.container(border=True):
            st.markdown(f"**{label}**")
            if f in UPLOAD_FIELDS:
                c1, c2, c3 = st.columns([4, 1, 1], vertical_alignment="bottom")
                c1.file_uploader(f"Upload {label}", type=["pdf", "docx", "txt"], key=f"{f}_file",
                                 label_visibility="collapsed")
                c2.button("Extract text", key=f"{f}_ex", on_click=_extract_cb, args=(f,), use_container_width=True)
                c3.button("Clear", key=f"{f}_clr", on_click=_clear_cb, args=(f,), use_container_width=True)
                if msg := ss.pop(f"_msg_{f}", None):
                    getattr(st, msg[0])(msg[1])
            st.text_area(label, key=f"{f}_text", height=110 if f == "gaps" else 180, label_visibility="collapsed",
                         placeholder="Describe requirements/technologies with limited experience..." if f == "gaps"
                         else f"Paste or extract the {label.lower()}...")
    if st.button("Check Information Completeness", type="primary"):
        with st.spinner("Checking information..."):
            try:
                ss.results["completeness"] = llm_api.check_completeness(context())
            except AppError as e:
                st.error(e)
    if res := ss.results.get("completeness"):
        with st.container(border=True):
            st.markdown(res)
