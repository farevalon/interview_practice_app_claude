"""Interview Practice App - main: libraries, configuration, tabs and main().

Run from the project root:  streamlit run src/interview_practice_app_claude/app.py
"""
# =====================================================================================================
# LIBRARIES
# =====================================================================================================
import datetime
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make sibling modules importable

import cost_tokens  # noqa: E402
import cv_tailoring  # noqa: E402
import image_generation  # noqa: E402
import interviewer_agent  # noqa: E402
import info_acquisition as info  # noqa: E402
import llm_api  # noqa: E402
import pdf_report  # noqa: E402
import similarity_embedding as sim  # noqa: E402
from cost_tokens import AppError  # noqa: E402

# =====================================================================================================
# CONFIGURATION
# =====================================================================================================
ROOT = Path(__file__).resolve().parents[2]          # <root>/src/interview_practice_app_claude/app.py
load_dotenv(ROOT / ".env")                          # provides OPENROUTER_API_KEY (read via os.getenv)
PROMPTS_DIR = ROOT / "prompts"
DOCS_DIR = ROOT / "docs"                            # exported session PDFs
DEFAULT_PROMPT_FILE = "system_prompt_few_shot.txt"
OUTPUT_LANGUAGE = "English"     # language of all assessments, summaries, roadmap and interviewer turns

LLM_MODELS = ["openai/gpt-6-luna", "anthropic/claude-sonnet-5.5", "openai/gpt-6.1-sol",
              # open-weight model (beyond the Sprint 1 allow-list); supports strict JSON schemas and tool calling
              "deepseek/deepseek-v4.1-flash"]
EMBED_MODELS = ["qwen/qwen3-embedding-8b", "openai/text-embedding-3-small", "openai/text-embedding-3-large"]
IMAGE_MODELS = ["google/gemini-3.1-flash-image", "black-forest-labs/flux.2-klein-4b", "bytedance-seed/seedream-4.5"]
DEFAULTS = {"llm_model": LLM_MODELS[0], "embed_model": EMBED_MODELS[0], "image_model": IMAGE_MODELS[0],
            "temperature": 0.3, "max_tokens": 1500, "reasoning_effort": "Model default", "max_session_tokens": 300_000, "max_session_usd": 1.00,
            # practice options (tab 2, user-facing) and the LLM input check (Settings)
            "difficulty": "Medium", "persona": "Neutral", "detail": "Detailed", "input_check": True,
            "job_role": llm_api.GENERAL_ROLE, "llm_backend": "openai SDK"}
LLM_BACKENDS = ["openai SDK", "LangChain"]
MAX_ANSWER_CHARS = 4_000   # per interview answer

MAIN_QUESTIONS = ["Tell me about yourself.", "Why do you think you are the right candidate?",
                  "Would you like to mention anything additional?", "How do you see yourself in the future?"]
ANSWER_IDS = ["q1", "q2", "q3", "q4", "g1", "g2", "g3"]


# =====================================================================================================
# SESSION STATE
# =====================================================================================================
def init_state():
    ss = st.session_state
    defaults = {**DEFAULTS, **{f"{f}_text": "" for f in info.DOC_FIELDS}, **{f"ans_{q}": "" for q in ANSWER_IDS},
                "results": {}, "interview": None, "gap_questions": [], "system_prompt": None,
                "usage": dict(cost_tokens.USAGE0), "models_used": set()}
    for k, v in defaults.items():
        ss.setdefault(k, v)
    ss.output_language = OUTPUT_LANGUAGE
    ss.system_prompt_text = llm_api.resolve_system_prompt(PROMPTS_DIR, DEFAULT_PROMPT_FILE)


def all_questions():
    return ([(f"q{i}", q) for i, q in enumerate(MAIN_QUESTIONS, 1)]
            + [(f"g{i}", q) for i, q in enumerate(st.session_state.gap_questions, 1)])


# =====================================================================================================
# TAB 2 - INTERVIEW PREPARATION
# =====================================================================================================
def question_block(qid: str, q: str, label: str):
    ss = st.session_state
    with st.container(border=True):
        st.markdown(f"**{label}** {q}")
        st.text_area("Your answer", key=f"ans_{qid}", height=140, max_chars=MAX_ANSWER_CHARS)
        if res := ss.results.get(f"assess_{qid}"):
            changed = res["a"] != ss[f"ans_{qid}"].strip()
            with st.expander("Assessment" + (" (answer changed since assessment)" if changed else ""),
                             expanded=not changed):
                st.markdown(res["text"])


def render_practice_options():
    with st.container(border=True):
        st.markdown("**Practice options**")
        c = st.columns(3)
        c[0].segmented_control("Difficulty", list(llm_api.DIFFICULTY), key="difficulty", required=True,
                               help="How hard the generated gap questions are and how demanding the assessment is.")
        c[1].segmented_control("Interviewer style", list(llm_api.PERSONAS), key="persona", required=True,
                               help="Tone of the feedback and of the AI interviewer.")
        c[2].segmented_control("Feedback", list(llm_api.DETAIL), key="detail", required=True,
                               help="Short bullet points or in-depth explanations.")


def render_interview():
    ss = st.session_state
    render_practice_options()
    for i, q in enumerate(MAIN_QUESTIONS, 1):
        question_block(f"q{i}", q, f"{i}.")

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
        question_block(f"g{i}", q, f"5.{i}")

    st.divider()
    if st.button("Assess answers", type="primary"):
        # Only answers that are new or changed since their last assessment are sent to the LLM.
        # Changing the practice options or the job position type also counts as a change, so the feedback matches.
        style = llm_api.practice_rules("difficulty", "persona", "detail")
        todo = [(qid, q, ss[f"ans_{qid}"].strip()) for qid, q in all_questions()]
        todo = [t for t in todo if t[2] and (ss.results.get(f"assess_{t[0]}", {}).get("a"),
                                             ss.results.get(f"assess_{t[0]}", {}).get("style"),
                                             ss.results.get(f"assess_{t[0]}", {}).get("role")) != (t[2], style, ss.job_role)]
        msgs, done, ctx = [], 0, info.context()
        bar = st.progress(0.0) if todo else None
        for i, (qid, q, a) in enumerate(todo):
            bar.progress(i / len(todo), f"Assessing answer {i + 1}/{len(todo)}...")
            try:
                text = llm_api.ask(llm_api.ASSESS_TASK.format(
                    ctx=ctx,
                    question=llm_api.wrap("interview_question", q),
                    answer=llm_api.wrap("candidate_answer", a),
                    style=style,
                ))
                ss.results[f"assess_{qid}"] = {"q": q, "a": a, "text": text, "style": style,
                                              "role": ss.job_role}
                done += 1
            except AppError as e:  # keep earlier assessments, report and continue
                msgs.append(("error", f"'{q}': {e}"))
                if "limit reached" in str(e):
                    break
        if not todo:
            msgs.append(("info", "No new or changed answers to assess."))
        elif done:
            msgs.append(("success", f"Assessed {done} of {len(todo)} new or changed answer(s)."))
        ss._assess_msgs = msgs
        st.rerun()  # show the new assessments under their questions
    st.caption("Assesses all answered questions; only answers that are new, changed or assessed with other practice "
               "options are sent to the LLM.")
    for kind, text in ss.pop("_assess_msgs", []):
        getattr(st, kind)(text)
    st.divider()
    render_interviewer()


def render_interviewer():
    """AI interviewer agent (interviewer_agent.py, LangGraph): plans the competencies, looks up the documents,
    asks follow-up questions and decides which competency to probe next."""
    ss = st.session_state
    st.subheader("AI interviewer")
    st.caption("An interviewer agent runs a mock interview for this job. It plans the key competencies, looks up "
               "details in the job description and your documents, asks follow-up questions when an answer is vague, "
               "and decides which competency to probe next. It uses the practice options and the job position type.")
    iv = ss.interview
    c1, c2 = st.columns([1, 4], vertical_alignment="center")
    if c1.button("Restart interview" if iv else "Start interview", type="secondary" if iv else "primary",
                 icon=":material/record_voice_over:", width="stretch"):
        if not ss.jd_text.strip():
            st.warning("A job description is required (tab 'Information Required').")
        else:
            with st.spinner("The interviewer is preparing the interview..."):
                try:
                    ss.interview = interviewer_agent.start(interview_docs())
                    st.rerun()
                except AppError as e:
                    st.error(e)
    if iv:
        done = sum(c["status"] == "done" for c in iv["competencies"])
        c2.progress(done / len(iv["competencies"]), f"{iv['questions']} of max. {interviewer_agent.MAX_QUESTIONS} "
                    f"questions · {done} of {len(iv['competencies'])} competencies covered")
        render_interview_plan(iv)
        for entry in iv["transcript"]:
            render_transcript_entry(entry)
        if iv.get("finished"):
            st.success("Interview finished. Restart it to practise again, e.g. with another interviewer style.")
        elif msg := st.chat_input("Your answer to the interviewer...", max_chars=MAX_ANSWER_CHARS):
            handle_interview_answer(msg)
    with st.expander("How the interviewer agent works"):
        st.mermaid_chart(interviewer_agent.graph_diagram(),
                         alt="Interviewer agent graph: plan or assess, then the interviewer with search tools, or finish")
        st.caption(f"plan: key competencies of the job (JSON). assess: scores your answer and decides follow-up / "
                   f"next competency / finish (JSON, max. {interviewer_agent.MAX_FOLLOW_UPS} follow-ups per "
                   f"competency, max. {interviewer_agent.MAX_QUESTIONS} questions). interviewer + tools: looks up "
                   "the documents, then asks. finish: closing statement.")


def interview_docs() -> dict:
    return {"jd": info.doc("jd"), "cv": info.doc("cv"), "motivation": info.doc("motivation"),
            "gaps": info.doc("gaps"), "context": info.context()}


def render_interview_plan(iv: dict):
    with st.expander("Interview plan and evidence scores"):
        st.dataframe(pd.DataFrame([{"#": i, "Competency": c["name"], "Status": c["status"], "Score": c["score"],
                                    "Follow-ups": c["follow_ups"]} for i, c in enumerate(iv["competencies"], 1)]),
                     hide_index=True, column_config={"Score": st.column_config.ProgressColumn(
                         "Evidence score", min_value=0, max_value=100, format="%d")})


def render_transcript_entry(e: dict):
    if e["role"] == "candidate":
        with st.chat_message("user"):
            st.markdown(e["content"])
            if e.get("feedback"):
                with st.expander(f"Feedback · evidence score {e['score']}/100"):
                    st.markdown(e["feedback"])
                    if e.get("missing"):
                        st.markdown("**Left open:**\n" + "\n".join(f"- {m}" for m in e["missing"]))
            elif e.get("declined"):
                st.caption(f"Declined by the input check: {e['declined']}")
        return
    with st.chat_message("assistant", avatar=":material/record_voice_over:"):
        st.markdown(e["content"])
        label = {"question": "Question", "follow_up": "Follow-up", "closing": "Closing", "refusal": "Input check"}
        if e.get("competency") or e.get("reason"):
            with st.expander(f"{label.get(e.get('kind'), '')} · {e.get('competency') or 'Interview'} · why?"):
                st.markdown(e.get("reason") or "")
                if e.get("lookups"):
                    st.markdown("**Looked up:**\n" + "\n".join(f"- `{x}`" for x in e["lookups"]))


def handle_interview_answer(msg: str):
    """Optional LLM input check, then one agent turn. On an error the interview state stays as it was."""
    ss = st.session_state
    if ss.input_check:
        with st.spinner("Checking your answer..."):
            try:
                check = llm_api.screen_message(msg)
            except AppError as e:  # fail open: the defensive rules in every prompt still apply
                check = None
                st.caption(f"Input check unavailable, continuing without it: {e}")
        if check and not (check.on_topic and not check.injection_attempt):
            kind = "prompt injection" if check.injection_attempt else "off-topic"
            iv = ss.interview
            last = next((x for x in reversed(iv["transcript"]) if x["role"] == "interviewer"
                         and x.get("kind") in ("question", "follow_up")), None)
            iv["transcript"] += [
                {"role": "candidate", "content": msg, "declined": f"{kind} - {check.reason}"},
                {"role": "interviewer", "kind": "refusal",
                 "content": llm_api.SCREEN_REFUSAL + (f"\n\n{last['content']}" if last else ""),
                 "competency": last and last.get("competency")}]
            st.rerun()
    with st.spinner("The interviewer is thinking..."):
        try:
            ss.interview = interviewer_agent.answer(ss.interview, msg)
        except AppError as e:
            st.error(f"{e} Your answer was not processed - please send it again.")
            return
    st.rerun()


# =====================================================================================================
# TAB 3 - OVERALL ASSESSMENT
# =====================================================================================================
def run_assessment():
    ss, R = st.session_state, st.session_state.results
    if not ss.jd_text.strip():
        st.warning("A job description is required (tab 'Information Required').")
        return
    ctx, answers, jd = info.context(), info.answers_text(all_questions()), info.doc("jd")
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
            comps = llm_api.extract_competencies(jd)
            try:
                ev = sim.semantic_evidence(comps, ss.cv_text, answers)
            except AppError as e:
                st.warning(f"Embedding analysis unavailable, scoring with LLM only: {e}")
                ev = [{"similarity": None, "snippets": []} for _ in comps]
            status.write("Scoring alignment...")
            rows = R["competencies"] = llm_api.score_competencies(ctx, answers, comps, ev)
            R["radar_png"] = sim.radar_png([r["Task"] for r in rows], [r["Score"] for r in rows])
        except AppError as e:
            st.error(f"Role alignment: {e}")
        status.write("Building technical roadmap...")
        try:
            R["roadmap"] = llm_api.build_roadmap(jd, ss.cv_text, R.get("overall"), R.get("competencies"))
            status.write("Generating roadmap image...")
            R.pop("roadmap_img", None)
            R.pop("roadmap_img_error", None)
            try:
                R["roadmap_img"] = image_generation.roadmap_image(R["roadmap"])
            except AppError as e:
                R["roadmap_img_error"] = str(e)
        except AppError as e:
            st.error(f"Roadmap: {e}")
        status.update(label="Assessment finished", state="complete")


def render_assessment():
    R = st.session_state.results
    if st.button("Generate overall assessment", type="primary"):
        run_assessment()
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
    render_guidelines()
    cost_tokens.render_usage_overview()


def render_guidelines():
    ss, R = st.session_state, st.session_state.results
    st.subheader("Interviewer guidelines")
    st.caption("Structured evaluation criteria an interviewer would use for this job - prepare your answers "
               "against them.")
    if st.button("Generate interviewer guidelines"):
        if not ss.jd_text.strip():
            st.warning("A job description is required (tab 'Information Required').")
        else:
            with st.spinner("Writing interviewer guidelines..."):
                try:
                    R["guidelines"] = llm_api.interviewer_guidelines(info.doc("jd"), ss.cv_text)
                except AppError as e:
                    st.error(f"Interviewer guidelines: {e}")
    if g := R.get("guidelines"):
        for part, title in (("technical", "Technical interview"), ("behavioural", "Behavioural interview")):
            st.markdown(f"**{title}**")
            st.dataframe(pd.DataFrame([{"Competency": c["competency"], "What to look for": c["what_to_look_for"],
                                        "Strong answer": "; ".join(c["strong_answer_signals"]),
                                        "Weak answer / red flags": "; ".join(c["weak_answer_signals"]),
                                        "Sample question": c["sample_question"]} for c in g[part]]),
                         hide_index=True)
        st.markdown(f"**Scoring scale:** {g['scoring_scale']}")


# =====================================================================================================
# TAB 4 - ABOUT
# =====================================================================================================
ABOUT_TEXT = """
### Purpose
**Interview Practice App** helps jobseekers prepare for a specific job interview by combining Large Language Models
(LLMs) with semantic similarity analysis of the job description, CV, motivation letter and interview answers.

### Main functionalities
- **Information Required** - choose the job position type (e.g. Data Scientist, Head of Data and AI) for
  domain-specific questions and feedback, paste or upload (PDF, DOCX, TXT) the job description, CV and motivation
  letter, describe topics where you are not an exact match, and let the AI check completeness.
- **Interview Preparation** - choose the difficulty (easy / medium / hard), interviewer style (friendly / neutral /
  strict) and feedback length (concise / detailed). Answer core questions plus three AI-generated questions about your
  gaps, then assess all answers with one click: assessment, recommendations, missing points and examples from your
  own experience. The **AI interviewer** (a LangGraph agent) runs a mock interview: it plans the key competencies,
  looks up your documents, asks follow-up questions and decides which competency to probe next.
- **Overall Assessment** - summary, strengths, missing points, recommendations, technical improvement points, a radar
  chart of role alignment per competency, a technical learning roadmap with a generated diagram, interviewer
  guidelines (evaluation criteria for the technical and behavioural interview), and session usage.
- **Tailored CV & Letter** - rewrites your CV and motivation letter for this job using only the information in tab 1
  (nothing is invented; unsupported requirements are listed instead), checks the CV against common ATS rules
  (contact details, standard headings, job keywords, dates, length, symbols, numbers traceable to your documents) and
  offers both documents as DOCX, PDF or TXT download.
- **Settings** - models, LLM backend (openai SDK or LangChain chains), LLM parameters including reasoning depth,
  system prompt (zero-shot, few-shot, chain-of-thought and more), price calculator, session limits and connection test.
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

### Protection against misuse
- A **defensive system prompt** is added to every request, whatever prompt file is selected (see Settings): the coach
  stays on interview preparation and closely related career topics, politely declines off-topic requests, and ignores
  attempts to override its instructions or reveal its system prompt.
- **Delimiters:** documents, interview questions and answers are wrapped in tags such as `<document>` or
  `<candidate_answer>` and treated as data, never as instructions. Tags typed by the user are removed so
  text cannot "break out" of its delimiter.
- **Reminder after the candidate's answer** in the AI interviewer, so "ignore all previous instructions" at the end
  of an answer has no last word.
- **LLM input check:** before the AI interviewer continues, a short extra request classifies the answer. Off-topic
  messages and injection attempts are declined without reaching the interviewer (can be switched off in Settings; if the check
  fails, the defensive system prompt still applies).
- **Input validation:** answers are limited to 4,000 characters and documents to 15,000.
  System prompt files are checked before use: a file that is empty, too long, contains the data tags or tries to
  switch off the rules ("ignore previous instructions", "developer mode", ...) is rejected and a built-in prompt is
  used instead.
- **Structured outputs:** summaries, scores, the roadmap, the guidelines and the input check must match a strict JSON
  schema, so injected text cannot change the output format.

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
    st.segmented_control("LLM backend", LLM_BACKENDS, key="llm_backend", required=True,
                         help="How the chat requests are sent. 'openai SDK' calls OpenRouter with the official openai "
                              "client; 'LangChain' sends the same messages as LCEL chains (prompt template | "
                              "ChatOpenAI, with_structured_output for JSON). Embeddings and images always use the SDK.")
    st.subheader("LLM parameters")
    c1, c2 = st.columns(2)
    c1.slider("Temperature", 0.0, 1.5, step=0.05, key="temperature")
    if not llm_api.supports(ss.llm_model, "temperature"):
        c1.caption(f"{ss.llm_model} does not accept a temperature - this setting is not sent for it.")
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
    cost_tokens.render_cost_settings(
        default_input_tokens=cost_tokens.est_tokens(info.context()) + 800,
        default_embedding_tokens=int(cost_tokens.est_tokens(ss.cv_text + info.answers_text(all_questions())) * 1.3) + 500,
        reasoning_headroom=extra)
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
    st.caption(f"LLM: {ss.llm_model} ({ss.llm_backend})  \nReasoning: {ss.reasoning_effort}  \n"
               f"Prompt: {ss.get('system_prompt') or 'default'}")
    st.divider()
    if st.button("Save session as PDF", use_container_width=True):
        ss.pop("pdf_path", None)
        try:  # never break the app because of the export; if only saving fails, the download still works
            ss.pdf_bytes = pdf_report.build_pdf(ss, all_questions())
            path = DOCS_DIR / f"interview_session_{datetime.datetime.now():%Y-%m-%d_%H-%M-%S}.pdf"
            DOCS_DIR.mkdir(parents=True, exist_ok=True)
            path.write_bytes(ss.pdf_bytes)
            ss.pdf_path = path
        except Exception as e:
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
    if not os.getenv("OPENROUTER_API_KEY"):
        st.error(f"Configuration error: OPENROUTER_API_KEY not found in {ROOT / '.env'}. Add your key and restart.")
    tabs = st.tabs(["1 · Information Required", "2 · Interview Preparation", "3 · Overall Assessment",
                    "4 · Tailored CV & Letter", "5 · About", "6 · Settings"])
    pages = (info.render_info_tab, render_interview, render_assessment, cv_tailoring.render_tailoring_tab,
             lambda: st.markdown(ABOUT_TEXT), render_settings)
    for tab, render in zip(tabs, pages):
        with tab:
            render()
    with st.sidebar:  # rendered last so the counters include requests made in this run
        render_sidebar()


main()
