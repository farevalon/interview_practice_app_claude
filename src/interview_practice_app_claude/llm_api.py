"""LLM and API calls, response handling, system prompts and the coaching prompts."""
import json
import os
import re
import time

import requests
import streamlit as st

from cost_tokens import AppError, est_tokens, guard, model_cost, record

BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_SYSTEM = ("You are an experienced, honest interview coach. Base every statement on the candidate's documents, "
                  "never invent experience, and give specific, actionable feedback.")
JSON_RULE = "\n\nRespond ONLY with valid JSON. No markdown fences, no commentary."
# Reasoning depth (OpenRouter unified "reasoning" parameter). Reasoning tokens are billed as output tokens and count
# against max_tokens, so extra headroom is reserved on top of "Maximum response tokens" (= visible answer length).
REASONING_OPTIONS = ["Model default", "Off", "Low", "Medium", "High"]
REASONING_HEADROOM = {"Low": 1024, "Medium": 4096, "High": 8192}

OVERALL_SECTIONS = [("strengths", "Key strengths to emphasize"), ("missing", "Key missing points"),
                    ("recommendations", "Key recommendations"), ("technical", "Key technical points to improve")]


# ================================================================ API call & response handling
def api_key():
    return os.getenv("OPENROUTER_API_KEY")  # loaded from <root>/.env by app.py via load_dotenv()


def _headers():
    return {"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8501", "X-Title": "Interview Practice App"}


def _explain(code: int, msg: str) -> str:
    low = msg.lower()
    if code == 401:
        return "Authentication failed - check OPENROUTER_API_KEY in your .env file."
    if code == 402:
        return "Insufficient OpenRouter credits - top up your account or lower usage."
    if code == 404 and "guardrail" in low:
        return ("The model is blocked by an OpenRouter guardrail / data policy (404). Allow the provider at "
                f"openrouter.ai/settings/privacy or choose another model in Settings. Details: {msg}")
    if code == 404:
        return f"Model or endpoint unavailable (404) - choose another model in Settings. Details: {msg}"
    if code == 403:
        return f"Request refused by moderation or permissions (403): {msg}"
    if code == 429:
        return "Rate limit reached (429) - wait a moment and try again."
    if code in (408, 504):
        return "The provider timed out - try again or use another model."
    if code >= 500:
        return f"Provider error ({code}) - try again later or use another model. Details: {msg}"
    return f"OpenRouter error {code}: {msg}"


def openrouter_post(path: str, payload: dict, timeout: int = 120) -> dict:
    """POST to OpenRouter with retries for 429/502/503 and readable errors. Used by all modules."""
    if not api_key():
        raise AppError("Configuration error: OPENROUTER_API_KEY is missing. Add it to the .env file in the project root.")
    for attempt in range(3):
        try:
            r = requests.post(BASE_URL + path, json=payload, headers=_headers(), timeout=timeout)
        except requests.Timeout:
            raise AppError(f"Request timed out after {timeout}s - try again or reduce the input size.")
        except requests.RequestException as e:
            raise AppError(f"Network error while contacting OpenRouter: {e}")
        try:
            data = r.json()
        except ValueError:
            data = {}
        err = data.get("error") if isinstance(data, dict) else None
        if r.ok and not err:
            return data if isinstance(data, dict) else {}
        if isinstance(err, dict):
            msg = str(err.get("message") or err)
            raw = (err.get("metadata") or {}).get("raw")
            msg += f" ({str(raw)[:200]})" if raw else ""
            code = err.get("code", r.status_code)
        else:
            msg, code = str(err or r.text[:300]), r.status_code
        try:
            code = int(code)
        except (TypeError, ValueError):
            code = r.status_code
        if code in (429, 502, 503) and attempt < 2:
            time.sleep(2 * (attempt + 1))
            continue
        raise AppError(_explain(code, msg))


def _text(data: dict):
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None, "no choices"
    ch = choices[0] or {}
    content = (ch.get("message") or {}).get("content") or ""
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content).strip(), ch.get("finish_reason")


def reasoning_headroom(effort=None) -> int:
    effort = effort or st.session_state.get("reasoning_effort", "Model default")
    return REASONING_HEADROOM.get(effort, 0)


def reasoning_payload(effort=None):
    """OpenRouter 'reasoning' object for the selected effort, or None to let the model decide."""
    effort = effort or st.session_state.get("reasoning_effort", "Model default")
    if effort == "Off":
        return {"enabled": False}
    if effort in REASONING_HEADROOM:
        return {"effort": effort.lower(), "exclude": True}  # reasoning is used, but its text is not returned
    return None


def llm_chat(messages, max_tokens=None, temperature=None, model=None) -> str:
    ss = st.session_state
    model = model or ss.llm_model
    max_tokens = int(max_tokens or ss.max_tokens) + reasoning_headroom()
    temperature = ss.temperature if temperature is None else temperature
    est_in = est_tokens(" ".join(str(m["content"]) for m in messages))
    guard(est_in + max_tokens, model_cost(model, est_in, max_tokens))
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
               "usage": {"include": True}}
    if (reasoning := reasoning_payload()) is not None:
        payload["reasoning"] = reasoning
    data = openrouter_post("/chat/completions", payload)
    text, reason = _text(data)
    record("llm", model, data.get("usage"), est_in, est_tokens(text) if text else 0)
    if text is None:
        raise AppError(f"Unexpected response structure from OpenRouter: {str(data)[:300]}")
    if not text:
        hint = (" The reasoning may have used up the token budget - lower the reasoning depth or raise "
                "'Maximum response tokens'." if reasoning_headroom() and reason == "length" else
                " Try increasing 'Maximum response tokens' or another model.")
        raise AppError(f"Empty response from {model} (finish_reason={reason}).{hint}")
    return text


def render_connection_test():
    ss = st.session_state
    st.subheader("OpenRouter connection")
    st.caption(f"API key loaded from .env: {'yes' if api_key() else 'no'}")
    if st.button("Test OpenRouter Connection"):
        if not api_key():
            st.error("OPENROUTER_API_KEY is not set. Add it to the .env file in the project root and restart the app.")
            return
        with st.spinner(f"Sending a minimal request to {ss.llm_model}..."):
            try:
                reply = llm_chat([{"role": "user", "content": "Reply with the single word OK."}], 64, 0)
                st.success(f"Connection successful - {ss.llm_model} replied: {reply[:80]}")
            except AppError as e:
                if str(e).startswith("Empty response"):
                    st.success(f"Connection successful - {ss.llm_model} answered (empty content for the tiny test).")
                else:
                    st.error(f"Connection failed: {e}")


# ================================================================ system prompts (<root>/prompts)
def list_prompts(folder) -> list:
    if not folder.exists():
        return []
    return sorted(p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in (".txt", ".md"))


def load_prompt(folder, name: str) -> str:
    try:
        return (folder / name).read_text(encoding="utf-8").strip() or DEFAULT_SYSTEM
    except OSError:
        return DEFAULT_SYSTEM


def resolve_system_prompt(folder, default_file: str) -> str:
    """Validate the selected prompt file (session state) and return its text; called once per run by app.py."""
    ss, files = st.session_state, list_prompts(folder)
    if not files:
        ss.system_prompt = None
        return DEFAULT_SYSTEM
    if ss.get("system_prompt") not in files:
        ss.system_prompt = default_file if default_file in files else files[0]
    return load_prompt(folder, ss.system_prompt)


def system_prompt() -> str:
    return st.session_state.get("system_prompt_text") or DEFAULT_SYSTEM


def render_prompt_settings(folder):
    st.subheader("System prompt")
    files = list_prompts(folder)
    if not files:
        st.warning(f"No .txt or .md files found in '{folder}'. A built-in default prompt is used.")
        return
    st.selectbox("Prompt file (applies to assessments, overall assessment and chatbot)", files, key="system_prompt")
    with st.expander("Preview selected prompt"):
        st.code(load_prompt(folder, st.session_state.system_prompt), language=None, wrap_lines=True)


# ================================================================ coaching prompts
def language_rule(language=None) -> str:
    """Output-language instruction; the language is configured in app.py (OUTPUT_LANGUAGE)."""
    lang = language or st.session_state.get("output_language", "English")
    return (f"\n\nLanguage rule: write your entire response in {lang}, even if the documents, questions or answers "
            "are written in another language. Keep JSON keys exactly as specified.")


def ask(task: str, max_tokens=None, language=None) -> str:
    rule = language_rule(language)
    return llm_chat([{"role": "system", "content": system_prompt() + rule},
                     {"role": "user", "content": task + rule}], max_tokens)


def parse_json(text: str):
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    for candidate in (t, (re.search(r"[\{\[].*[\}\]]", t, re.S) or [None])[0]):
        if candidate:
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass
    raise AppError("The model did not return valid JSON. Try again or increase 'Maximum response tokens'.")


def ask_json(task: str, min_tokens: int = 2000, language=None) -> dict:
    data = parse_json(ask(task + JSON_RULE, max(st.session_state.max_tokens, min_tokens), language))
    if not isinstance(data, dict):
        raise AppError("Unexpected JSON structure returned by the model.")
    return data


def _clamp(x) -> int:
    try:
        return max(0, min(100, int(round(float(x)))))
    except (TypeError, ValueError):
        return 0


def evidence_level(score: int) -> str:
    return "Strong" if score >= 70 else "Partial" if score >= 35 else "Missing"


def _as_list(x):
    return [str(i) for i in x] if isinstance(x, list) else ([str(x)] if x else [])


def check_completeness(ctx: str) -> str:
    return ask(f"{ctx}\n\nTask: Check whether the information above is complete enough to prepare for this "
               "interview. For each section (Job Description, Topics Not an Exact Match, CV, Motivation Letter) give: "
               "status (complete / incomplete / missing), what is missing or vague (e.g. dates, responsibilities, "
               "measurable results, tech stack, role details) and concrete recommendations. End with a short overall "
               "verdict. Use Markdown.")


def assess_answer(ctx: str, question: str, answer: str) -> str:
    return ask(f"{ctx}\n\n### Interview question\n{question}\n\n### Candidate's answer\n{answer}\n\n"
               "Task: Evaluate the answer against the job description, CV and motivation letter. Markdown sections:\n"
               "**Score** (1-10 with one-line justification)\n**Assessment**\n**Strengths**\n"
               "**Recommendations for improvement**\n**Missing technical or professional information**\n"
               "**Relevant examples from your experience to add** (only from the CV/letter - never invent)\n"
               "**Improved answer outline** (bullets)")


def generate_gap_questions(ctx: str) -> list:
    data = ask_json(f"{ctx}\n\nTask: Write exactly three specific, realistic interview questions that probe the "
                    "job requirements where the candidate is not an exact match (use 'Topics Not an Exact Match' and "
                    'gaps between job description and CV). Return {"questions": ["...", "...", "..."]}', 800,
                    language="the language of the job description")
    qs = [str(q).strip() for q in data.get("questions", []) if str(q).strip()][:3]
    if len(qs) < 3:
        raise AppError("The model did not return three questions - please try again.")
    return qs


def overall_assessment(ctx: str, answers: str, assessments: str) -> dict:
    data = ask_json(f"{ctx}\n\n### Interview answers\n{answers or '(none)'}\n\n### Per-answer assessments\n"
                    f"{assessments or '(none)'}\n\nTask: Write the overall assessment of this interview preparation "
                    'session. Return {"summary": "...", "strengths": [], "missing": [], "recommendations": [], '
                    '"technical": []} - strengths = key strengths to emphasize, missing = key missing points, '
                    "recommendations = key recommendations, technical = key technical points to improve. "
                    "3-7 specific items per list.", 2500)
    return {"summary": str(data.get("summary", "")), **{k: _as_list(data.get(k)) for k, _ in OVERALL_SECTIONS}}


def extract_competencies(jd: str) -> list:
    data = ask_json(f"### Job Description\n{jd}\n\nTask: Extract the 5-8 most important competencies and "
                    "responsibilities of this job. Merge duplicates, be specific (e.g. 'Deploy ML models on AWS', not "
                    "'Technical skills'). Return "
                    '{"competencies": [{"name": "short name, max 6 words", "description": "one sentence"}]}', 1200)
    comps = [c for c in data.get("competencies", []) if isinstance(c, dict) and c.get("name")][:8]
    for c in comps:
        c["name"], c["description"] = str(c["name"]), str(c.get("description") or c["name"])
    if len(comps) < 3:
        raise AppError("Fewer than three competencies could be extracted from the job description.")
    return comps


def score_competencies(ctx: str, answers: str, comps, ev) -> list:
    lines = []
    for i, (c, e) in enumerate(zip(comps, ev), 1):
        sim = "n/a" if e["similarity"] is None else f"{e['similarity']:.2f}"
        snips = "\n".join(f"  - [{src}] {t[:300]}" for src, t in e["snippets"]) or "  - (none)"
        lines.append(f"Task {i}: {c['name']} - {c['description']}\n  semantic similarity: {sim}\n  closest passages:\n{snips}")
    data = ask_json(
        f"{ctx}\n\n### Interview answers\n{answers or '(none)'}\n\n### Competencies with semantic retrieval\n"
        + "\n".join(lines) +
        "\n\nTask: Score the candidate's alignment with each competency on a 0-100 scale.\n"
        "- Strong evidence (70-100): concrete, demonstrated experience (projects, responsibilities, results, duration).\n"
        "- Partial evidence (35-69): related/transferable experience, limited depth, or mentioned without proof.\n"
        "- Missing evidence (0-34): no credible evidence.\n"
        "Semantic similarity is only a retrieval hint: keyword overlap without demonstrated experience must NOT get a "
        "high score. Never invent experience. Return "
        '{"scores": [{"task": 1, "score": 0, "evidence": "supporting evidence or none", "action": "preparation action"}]}',
        2500)
    by = {}
    for s in data.get("scores", []):
        if isinstance(s, dict):
            try:
                by[int(s.get("task"))] = s
            except (TypeError, ValueError):
                pass
    rows = []
    for i, (c, e) in enumerate(zip(comps, ev), 1):
        s = by.get(i, {})
        sc = _clamp(s.get("score"))
        rows.append({"Task": f"Task {i}", "Competency": c["name"], "Description": c["description"], "Score": sc,
                     "Evidence level": evidence_level(sc), "Semantic similarity": e["similarity"],
                     "Supporting evidence": str(s.get("evidence", "")), "Preparation action": str(s.get("action", ""))})
    return rows


def build_roadmap(jd: str, cv: str, over: dict, rows) -> dict:
    tech = "\n".join(f"- {t}" for t in (over or {}).get("technical", [])) or "(none)"
    weak = "\n".join(f"- {r['Competency']} ({r['Score']}/100): {r['Preparation action']}"
                     for r in rows or [] if r["Score"] < 70) or "(none)"
    data = ask_json(
        f"### Job Description\n{jd}\n\n### CV\n{cv[:6000]}\n\n### Technical points to improve\n{tech}\n\n"
        f"### Weak competencies\n{weak}\n\nTask: Build a technical development roadmap derived from this assessment: "
        '3-7 stages in recommended learning order. Return {"stages": [{"stage": "name", "priority": "High|Medium|Low", '
        '"skills": [], "tools": [], "depends_on": ["earlier stage names"], '
        '"exercises": ["practical exercises or projects"], "duration": "e.g. 1-2 weeks"}], '
        '"sequence_notes": "why this order"}', 2500)
    stages = [s for s in data.get("stages", []) if isinstance(s, dict) and s.get("stage")]
    if not stages:
        raise AppError("The model returned an empty roadmap.")
    for s in stages:
        for k in ("skills", "tools", "depends_on", "exercises"):
            s[k] = _as_list(s.get(k))
    return {"stages": stages, "sequence_notes": str(data.get("sequence_notes", ""))}


def roadmap_md(rm: dict) -> str:
    out = []
    for i, s in enumerate(rm["stages"], 1):
        dur = f", {s['duration']}" if s.get("duration") else ""
        out.append(f"**{i}. {s['stage']}** - priority {s.get('priority', '-')}{dur}")
        for label, k in (("Skills", "skills"), ("Tools", "tools"), ("Depends on", "depends_on"), ("Exercises", "exercises")):
            if s[k]:
                out.append(f"- {label}: {', '.join(s[k])}")
    if rm.get("sequence_notes"):
        out.append(f"\n**Learning sequence:** {rm['sequence_notes']}")
    return "\n".join(out)
