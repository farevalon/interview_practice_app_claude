"""Interview Practice App (simple) - main: libraries, configuration, tabs and main().

Run from the project root:  streamlit run src/interview_practice_app_simple/app.py
"""
# =====================================================================================================
# LIBRARIES
# =====================================================================================================
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make sibling modules importable

import cost_tokens  # noqa: E402
import image_generation  # noqa: E402
import info_acquisition as info  # noqa: E402
import llm_api  # noqa: E402
import pdf_report  # noqa: E402
import similarity_embedding as sim  # noqa: E402
from cost_tokens import AppError  # noqa: E402

# =====================================================================================================
# CONFIGURATION
# =====================================================================================================
ROOT = Path(__file__).resolve().parents[2]          # <root>/src/interview_practice_app_simple/app.py
load_dotenv(ROOT / ".env")                          # provides OPENROUTER_API_KEY (read via os.getenv in llm_api)
PROMPTS_DIR = ROOT / "prompts"
DOCS_DIR = ROOT / "docs"                            # exported session PDFs
DEFAULT_PROMPT_FILE = "system_prompt_zero.txt"
OUTPUT_LANGUAGE = "English"     # language of all assessments, summaries, roadmap and chatbot replies

LLM_MODELS = ["openai/gpt-6-luna", "anthropic/claude-sonnet-5.5", "openai/gpt-6.1-sol"]
EMBED_MODELS = ["qwen/qwen3-embedding-8b", "openai/text-embedding-3-small", "openai/text-embedding-3-large"]
IMAGE_MODELS = ["google/gemini-3.1-flash-image", "black-forest-labs/flux.2-klein-4b", "bytedance-seed/seedream-4.5"]
DEFAULTS = {"llm_model": LLM_MODELS[0], "embed_model": EMBED_MODELS[0], "image_model": IMAGE_MODELS[0],
            "temperature": 0.3, "max_tokens": 1500, "reasoning_effort": "Model default", "max_session_tokens": 300_000, "max_session_usd": 1.00}

MAIN_QUESTIONS = ["Tell me about yourself.", "Why do you think you are the right candidate?",
                  "Would you like to mention anything additional?", "How do you see yourself in the future?"]
ANSWER_IDS = ["q1", "q2", "q3", "q4", "g1", "g2", "g3"]


# =====================================================================================================
# SESSION STATE
# =====================================================================================================
def init_state():
    ss = st.session_state
    for k, v in DEFAULTS.items():
        ss.setdefault(k, v)
    for f in info.DOC_FIELDS:
        ss.setdefault(f"{f}_text", "")
    for q in ANSWER_IDS:
        ss.setdefault(f"ans_{q}", "")
    for k, v in (("results", {}), ("chat", []), ("gap_questions", []), ("system_prompt", None)):
        ss.setdefault(k, v)
    ss.output_language = OUTPUT_LANGUAGE
    cost_tokens.init_usage()
    ss.system_prompt_text = llm_api.resolve_system_prompt(PROMPTS_DIR, DEFAULT_PROMPT_FILE)


def all_questions():
    return ([(f"q{i}", q) for i, q in enumerate(MAIN_QUESTIONS, 1)]
            + [(f"g{i}", q) for i, q in enumerate(st.session_state.gap_questions, 1)])


# =====================================================================================================
# TAB 2 - INTERVIEW PREPARATION
# =====================================================================================================
def _assess_all():
    """One button: assess every answered question that is new or changed since its last assessment."""
    ss, msgs = st.session_state, []
    todo = [(qid, q) for qid, q in all_questions() if ss[f"ans_{qid}"].strip()
            and ss.results.get(f"assess_{qid}", {}).get("a") != ss[f"ans_{qid}"].strip()]
    if not todo:
        msgs.append(("info", "No new or changed answers to assess."))
    else:
        bar, ctx, done = st.progress(0.0), info.context(), 0
        for i, (qid, q) in enumerate(todo, 1):
            bar.progress((i - 1) / len(todo), f"Assessing answer {i}/{len(todo)}...")
            a = ss[f"ans_{qid}"].strip()
            try:
                ss.results[f"assess_{qid}"] = {"q": q, "a": a, "text": llm_api.assess_answer(ctx, q, a)}
                done += 1
            except AppError as e:  # keep earlier assessments, report and continue
                msgs.append(("error", f"'{q}': {e}"))
                if "limit reached" in str(e):
                    break
        if done:
            msgs.append(("success", f"Assessed {done} of {len(todo)} new or changed answer(s)."))
    ss._assess_msgs = msgs
    st.rerun()  # show the new assessments under their questions


def _chatbot():
    ss = st.session_state
    st.subheader("Interview coach chatbot")
    c1, c2 = st.columns([5, 1])
    c1.caption("Ask anything about the interview - it knows your documents and uses the selected model and system prompt.")
    if c2.button("Clear conversation", use_container_width=True):
        ss.chat = []
    for m in ss.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    if msg := st.chat_input("Ask the interview coach..."):
        ss.chat.append({"role": "user", "content": msg})
        with st.chat_message("user"):
            st.markdown(msg)
        system = (f"{llm_api.system_prompt()}\n\nCandidate context:\n{info.context()}\n\n"
                  f"Interview answers:\n{info.answers_text(all_questions())}"
                  f"{llm_api.language_rule()} Switch language only if the candidate explicitly asks for it.")
        with st.chat_message("assistant"), st.spinner("Thinking..."):
            try:
                reply = llm_api.llm_chat([{"role": "system", "content": system}] + ss.chat[-20:])
                ss.chat.append({"role": "assistant", "content": reply})
                st.markdown(reply)
            except AppError as e:
                ss.chat.pop()
                st.error(e)


def _question_block(qid: str, q: str, label: str):
    ss = st.session_state
    with st.container(border=True):
        st.markdown(f"**{label}** {q}")
        st.text_area("Your answer", key=f"ans_{qid}", height=140)
        if res := ss.results.get(f"assess_{qid}"):
            changed = res.get("a") != ss[f"ans_{qid}"].strip()
            with st.expander("Assessment" + (" (answer changed since assessment)" if changed else ""),
                             expanded=not changed):
                st.markdown(res["text"])


def render_interview():
    ss = st.session_state
    for i, q in enumerate(MAIN_QUESTIONS, 1):
        _question_block(f"q{i}", q, f"{i}.")

    st.subheader("5. Topics where you are not an exact match")
    if not ss.gaps_text.strip():
        st.info("Tip: describe your gaps under 'Topics Not an Exact Match' for more targeted questions.")
    if st.button("Regenerate gap questions" if ss.gap_questions else "Generate 3 gap questions"):
        with st.spinner("Generating questions..."):
            try:
                ss.gap_questions = llm_api.generate_gap_questions(info.context())
                for i in (1, 2, 3):  # widgets g1-g3 are not rendered yet in this run -> safe to reset
                    ss[f"ans_g{i}"] = ""
                    ss.results.pop(f"assess_g{i}", None)
            except AppError as e:
                st.error(e)
    for i, q in enumerate(ss.gap_questions, 1):
        _question_block(f"g{i}", q, f"5.{i}")

    st.divider()
    if st.button("Assess answers", type="primary"):
        _assess_all()
    st.caption("Assesses all answered questions; only new or changed answers are sent to the LLM.")
    for kind, text in ss.pop("_assess_msgs", []):
        getattr(st, kind)(text)
    st.divider()
    _chatbot()


# =====================================================================================================
# TAB 3 - OVERALL ASSESSMENT
# =====================================================================================================
def _run_assessment():
    ss, R = st.session_state, st.session_state.results
    if not ss.jd_text.strip():
        st.warning("A job description is required (tab 'Information Required').")
        return
    ctx, answers = info.context(), info.answers_text(all_questions())
    with st.status("Generating overall assessment...", expanded=True) as status:
        status.write("Summary...")
        try:
            assessments = "\n\n".join(f"Q: {r['q']}\nAssessment: {r['text'][:1500]}"
                                      for k, r in R.items() if k.startswith("assess_"))
            R["overall"] = llm_api.overall_assessment(ctx, answers, assessments)
        except AppError as e:
            st.error(f"Summary: {e}")
        status.write("Extracting competencies and semantic evidence...")
        try:
            comps = llm_api.extract_competencies(info.doc("jd"))
            try:
                ev = sim.semantic_evidence(comps, ss.cv_text, answers)
            except AppError as e:
                st.warning(f"Embedding analysis unavailable, scoring with LLM only: {e}")
                ev = [{"similarity": None, "snippets": []} for _ in comps]
            status.write("Scoring alignment...")
            rows = llm_api.score_competencies(ctx, answers, comps, ev)
            R["competencies"] = rows
            R["radar_png"] = sim.radar_png([r["Task"] for r in rows], [r["Score"] for r in rows])
        except AppError as e:
            st.error(f"Role alignment: {e}")
        status.write("Building technical roadmap...")
        try:
            R["roadmap"] = llm_api.build_roadmap(info.doc("jd"), ss.cv_text, R.get("overall"), R.get("competencies"))
            status.write("Generating roadmap image...")
            try:
                R["roadmap_img"] = image_generation.generate_image(image_generation.image_prompt(R["roadmap"]))
                R.pop("roadmap_img_error", None)
            except AppError as e:
                R.pop("roadmap_img", None)
                R["roadmap_img_error"] = str(e)
        except AppError as e:
            st.error(f"Roadmap: {e}")
        status.update(label="Assessment finished", state="complete")


def render_assessment():
    R = st.session_state.results
    if st.button("Generate overall assessment", type="primary"):
        _run_assessment()
    if o := R.get("overall"):
        st.subheader("Summary")
        st.write(o["summary"])
        cols = st.columns(2)
        for i, (k, title) in enumerate(llm_api.OVERALL_SECTIONS):
            with cols[i % 2].container(border=True):
                st.markdown(f"**{title}**")
                st.markdown("\n".join(f"- {x}" for x in o[k]) or "-")
    if rows := R.get("competencies"):
        st.subheader("Semantic similarity and role alignment")
        progress = st.column_config.ProgressColumn("Alignment score", min_value=0, max_value=100, format="%d")
        c1, c2 = st.columns([2, 3])
        c1.image(R["radar_png"])
        c2.dataframe(pd.DataFrame(rows)[["Task", "Competency", "Score", "Evidence level"]], hide_index=True,
                     column_config={"Score": progress})
        st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
            "Score": progress, "Semantic similarity": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Scores (0-100) come from LLM evaluation of concrete evidence; semantic similarity is only used to "
                   "retrieve relevant passages. Strong >= 70, Partial 35-69, Missing < 35.")
    if rm := R.get("roadmap"):
        st.subheader("Technical development roadmap")
        st.dataframe(pd.DataFrame([{"Stage": f"{i}. {s['stage']}", "Priority": s.get("priority", ""),
                                    "Duration": s.get("duration", ""), "Skills": ", ".join(s["skills"]),
                                    "Tools": ", ".join(s["tools"]), "Depends on": ", ".join(s["depends_on"]),
                                    "Exercises / projects": "; ".join(s["exercises"])}
                                   for i, s in enumerate(rm["stages"], 1)]), hide_index=True)
        if rm.get("sequence_notes"):
            st.markdown(f"**Learning sequence:** {rm['sequence_notes']}")
        if R.get("roadmap_img"):
            st.image(R["roadmap_img"], caption=f"Roadmap generated with {st.session_state.image_model}")
        elif R.get("roadmap_img_error"):
            st.error("Roadmap image could not be generated - the textual roadmap above remains valid. "
                     f"{R['roadmap_img_error']}")
    cost_tokens.render_usage_overview()


# =====================================================================================================
# TAB 4 - ABOUT
# =====================================================================================================
ABOUT_TEXT = """
### Purpose
**Interview Practice App** helps jobseekers prepare for a specific job interview by combining Large Language Models
(LLMs) with semantic similarity analysis of the job description, CV, motivation letter and interview answers.

### Main functionalities
- **Information Required** - paste or upload (PDF, DOCX, TXT) the job description, CV and motivation letter, describe
  topics where you are not an exact match, and let the AI check completeness.
- **Interview Preparation** - answer core questions plus three AI-generated questions about your gaps, then assess all
  answers with one click: assessment, recommendations, missing points and examples from your own experience.
  A chatbot answers follow-up questions.
- **Overall Assessment** - summary, strengths, missing points, recommendations, technical improvement points, a radar
  chart of role alignment per competency, a technical learning roadmap with a generated diagram, and session usage.
- **Settings** - models, LLM parameters including reasoning depth, system prompt (zero-shot, chain-of-thought, few-shot), price calculator,
  session limits and connection test.
- **PDF export** - the entire session can be downloaded as a PDF report from the sidebar.

### Target group
Jobseekers, career changers and graduates preparing for interviews - and career coaches supporting them.

### How AI supports interview preparation
The LLM reads your documents and acts as an interviewer and coach: it evaluates answers against the role, identifies
gaps, suggests concrete examples from *your* CV (never invented ones) and proposes a learning roadmap.

### How semantic similarity supports the assessment
Competencies are extracted dynamically from the job description. CV and interview answers are split into passages and
embedded; cosine similarity retrieves the passages closest to each competency. The LLM then judges these passages,
classifies the evidence as **strong**, **partial** or **missing** and assigns a 0-100 score. Similarity alone is never
treated as proof of competence - keyword overlap without demonstrated experience does not produce a high score.

### How tokens and costs are calculated
- Each OpenRouter response usually includes token usage and the actual cost. These are recorded as **actual**.
- If cost is missing, it is **estimated** from OpenRouter model pricing (USD per input/output token). If token usage is
  missing, tokens are estimated at ~4 characters per token. Estimated values are shown separately.
- Before every request the app estimates input tokens + maximum response tokens and blocks the request if the session
  token or price limit would be exceeded.
- **Reasoning depth:** with Low/Medium/High the model thinks before answering. Reasoning tokens are billed as output
  tokens, so 1,024 / 4,096 / 8,192 extra tokens are reserved per request and included in limits and projections.
- The **price calculator** in Settings is a projection (worst case: every response uses the maximum response tokens) and
  is kept separate from the actual session cost.
"""


# =====================================================================================================
# TAB 5 - SETTINGS
# =====================================================================================================
def render_settings():
    ss = st.session_state
    st.subheader("Models")
    c = st.columns(3)
    c[0].selectbox("LLM model", LLM_MODELS, key="llm_model")
    c[1].selectbox("Embedding model", EMBED_MODELS, key="embed_model")
    c[2].selectbox("Image generation model", IMAGE_MODELS, key="image_model")
    st.subheader("LLM parameters")
    c1, c2 = st.columns(2)
    c1.slider("Temperature", 0.0, 1.5, step=0.05, key="temperature")
    c2.number_input("Maximum response tokens", 128, 32_000, step=128, key="max_tokens")
    c1.number_input("Maximum session tokens", 1_000, 50_000_000, step=10_000, key="max_session_tokens")
    c2.number_input("Maximum session price (USD)", 0.0, 1_000.0, step=0.10, format="%.2f", key="max_session_usd")
    c1.selectbox("Reasoning depth (thinking effort)", llm_api.REASONING_OPTIONS, key="reasoning_effort",
                 help="How much the model thinks before answering. Higher = more thorough but slower and more "
                      "expensive. 'Model default' sends no setting; 'Off' may be rejected by models that always reason.")
    if extra := llm_api.reasoning_headroom():
        c2.caption(f"Reasoning adds up to {extra:,} tokens per request on top of the maximum response tokens "
                   f"(sent as max_tokens = {ss.max_tokens + extra:,}). Reasoning tokens are billed as output tokens.")
    st.divider()
    llm_api.render_prompt_settings(PROMPTS_DIR)
    st.divider()
    cost_tokens.render_calculator(
        default_input_tokens=cost_tokens.est_tokens(info.context()) + 800,
        default_embedding_tokens=int(cost_tokens.est_tokens(ss.cv_text + info.answers_text(all_questions())) * 1.3) + 500,
        reasoning_headroom=llm_api.reasoning_headroom())
    st.divider()
    cost_tokens.render_limits()
    st.divider()
    llm_api.render_connection_test()


# =====================================================================================================
# SIDEBAR
# =====================================================================================================
def render_sidebar():
    ss = st.session_state
    tok, cost = cost_tokens.totals()
    st.subheader("Session")
    st.metric("Tokens used", f"{tok:,}", help=f"Limit {ss.max_session_tokens:,}")
    st.metric("Cost (USD)", f"${cost:.4f}", help=f"Limit ${ss.max_session_usd:.2f}")
    st.caption(f"LLM: {ss.llm_model}  \nReasoning: {ss.reasoning_effort}  \n"
               f"Prompt: {ss.get('system_prompt') or 'default'}")
    st.divider()
    if st.button("Save session as PDF", use_container_width=True):
        try:
            ss.pdf_bytes = pdf_report.build_pdf(ss, all_questions())
            ss.pdf_path = pdf_report.save_pdf(ss.pdf_bytes, DOCS_DIR)
        except OSError as e:  # PDF built, but the folder is not writable
            ss.pop("pdf_path", None)
            st.error(f"Could not write to {DOCS_DIR}: {e}")
        except Exception as e:  # never break the app because of the export
            st.error(f"PDF export failed: {e}")
    if ss.get("pdf_path"):
        st.success(f"Saved to docs/{ss.pdf_path.name}")
    if ss.get("pdf_bytes"):
        st.download_button("⬇ Download PDF", ss.pdf_bytes, ss.pdf_path.name if ss.get("pdf_path")
                           else "interview_session.pdf", "application/pdf", use_container_width=True)


# =====================================================================================================
# MAIN
# =====================================================================================================
def main():
    st.set_page_config(page_title="Interview Practice App", page_icon="🎯", layout="wide")
    init_state()
    st.title("🎯 Interview Practice App")
    if not llm_api.api_key():
        st.error(f"Configuration error: OPENROUTER_API_KEY not found in {ROOT / '.env'}. Add your key and restart.")
    tabs = st.tabs(["1 · Information Required", "2 · Interview Preparation", "3 · Overall Assessment", "4 · About",
                    "5 · Settings"])
    pages = (info.render_info_tab, render_interview, render_assessment, lambda: st.markdown(ABOUT_TEXT), render_settings)
    for tab, render in zip(tabs, pages):
        with tab:
            render()
    with st.sidebar:  # rendered last so the counters include requests made in this run
        render_sidebar()


main()
