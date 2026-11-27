"""Information acquisition: document fields, PDF/DOCX/TXT extraction, candidate context and tab 1 UI."""
import io

import streamlit as st

import llm_api
from cost_tokens import AppError

DOC_FIELDS = {"jd": "Job Description", "gaps": "Topics Not an Exact Match", "cv": "CV", "motivation": "Motivation Letter"}
UPLOAD_FIELDS = ("jd", "cv", "motivation")
MAX_DOC_CHARS = 15_000  # per document, keeps prompts bounded


def doc(key: str) -> str:
    return (st.session_state.get(f"{key}_text") or "").strip()[:MAX_DOC_CHARS]


def context() -> str:
    """All candidate documents, each inside <document name="..."> delimiters (data, never instructions)."""
    return "\n\n".join(llm_api.wrap("document", doc(k) or "(not provided)", name=label)
                       for k, label in DOC_FIELDS.items())


def answers_text(questions) -> str:
    """Answered questions as delimited <interview_question> / <candidate_answer> pairs."""
    answers = ((q, st.session_state.get(f"ans_{qid}", "").strip()) for qid, q in questions)
    return "\n\n".join(f"{llm_api.wrap('interview_question', q)}\n{llm_api.wrap('candidate_answer', a)}"
                       for q, a in answers if a)


def _document_cb(field: str, clear: bool = False):
    """Extract (or clear) a document. Runs as on_click callback, before widgets are rebuilt, so writing the
    text-area key is safe."""
    ss, file = st.session_state, st.session_state.get(f"{field}_file")
    if clear:
        ss[f"{field}_text"] = ""
        return
    if file is None:
        ss[f"_msg_{field}"] = ("warning", "Upload a document first.")
        return
    try:
        name, data = file.name.lower(), file.getvalue()
        if name.endswith(".pdf"):
            from pypdf import PdfReader
            text = "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
        elif name.endswith(".docx"):
            import docx
            d = docx.Document(io.BytesIO(data))
            text = "\n".join(x for x in [p.text for p in d.paragraphs]
                             + [c.text for t in d.tables for row in t.rows for c in row.cells] if x.strip())
        elif name.endswith(".txt"):
            text = data.decode("utf-8", errors="replace")
        else:
            raise ValueError("Unsupported file type - use PDF, DOCX or TXT.")
        text = text.strip()
        cut = len(text) > MAX_DOC_CHARS
        ss[f"{field}_text"] = text = text[:MAX_DOC_CHARS]  # the text area has the same max_chars limit
        ss[f"_msg_{field}"] = (("warning" if cut else "success",
                                f"Extracted {len(text):,} characters from {file.name}"
                                + (f" (shortened to the limit of {MAX_DOC_CHARS:,})" if cut else "")
                                + " - edit below if needed.")
                               if text else ("warning", "No text found (scanned PDF?). Paste the text manually."))
    except Exception as e:  # corrupt or unsupported files
        ss[f"_msg_{field}"] = ("error", f"Extraction failed: {e}")


def render_info_tab():
    ss = st.session_state
    with st.container(border=True):
        st.selectbox("Job position type", list(llm_api.JOB_ROLES), key="job_role",
                     help="Adds domain focus (typical competencies, what strong evidence looks like) to all questions, "
                          "assessments and the AI interviewer. The job description always takes precedence.")
    for f, label in DOC_FIELDS.items():
        with st.container(border=True):
            st.markdown(f"**{label}**")
            if f in UPLOAD_FIELDS:
                c1, c2, c3 = st.columns([4, 1, 1], vertical_alignment="bottom")
                c1.file_uploader(f"Upload {label}", type=["pdf", "docx", "txt"], key=f"{f}_file",
                                 label_visibility="collapsed")
                c2.button("Extract text", key=f"{f}_ex", on_click=_document_cb, args=(f,), use_container_width=True)
                c3.button("Clear", key=f"{f}_clr", on_click=_document_cb, args=(f, True), use_container_width=True)
                if msg := ss.pop(f"_msg_{f}", None):
                    getattr(st, msg[0])(msg[1])
            st.text_area(label, key=f"{f}_text", height=110 if f == "gaps" else 180, label_visibility="collapsed",
                         max_chars=MAX_DOC_CHARS,
                         placeholder="Describe requirements/technologies with limited experience..." if f == "gaps"
                         else f"Paste or extract the {label.lower()}...")
    if st.button("Check Information Completeness", type="primary"):
        with st.spinner("Checking information..."):
            try:
                ss.results["completeness"] = llm_api.ask(llm_api.COMPLETENESS_TASK.format(ctx=context()))
            except AppError as e:
                st.error(e)
    if res := ss.results.get("completeness"):
        with st.container(border=True):
            st.markdown(res)
