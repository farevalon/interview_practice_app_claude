# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Requires Python 3.14 (`.python-version`) and `uv`. `OPENROUTER_API_KEY` goes in `<root>/.env` (see `.env.example`).

```bash
uv sync                                                        # install deps into .venv
uv run streamlit run src/interview_practice_app_claude/app.py  # run the app
uv run interview-practice-app                                  # same, via the console script (extra args go to streamlit)
uv add <pkg>                                                   # add a dependency; also update requirements.txt
uv run python scripts/compare_prompts.py                       # prompt/settings comparison (PAID calls, ask first)
uv run python scripts/judge_prompts.py                         # LLM-as-a-judge with deepeval (PAID, ~$0.21, ask first)
```

The console script calls `main()` in `__init__.py`, which runs `streamlit run app.py` through `streamlit.web.cli`.
It must not import `app.py`, because that module renders the page when imported. `fpdf2` and `plotly` are declared
dependencies but not imported anywhere (the PDF uses ReportLab, the radar chart matplotlib).

`scripts/compare_prompts.py` doesn't use Streamlit. It imports `llm_api` and rebuilds the assessment messages
itself (`ASSESS_TASK`, `GUARDRAILS`, `wrap`, `language_rule`), so if you change how `ask()` composes messages, update
`messages()` there too. It uses only fictional data from `scripts/sample_data/` and writes to `scripts/results/`.
`scripts/judge_prompts.py` (LLM-as-a-judge, also PAID) imports `compare_prompts` for generation and scores the
outputs with deepeval G-Eval metrics. The judge is deepeval's `OpenRouterModel` (`anthropic/claude-sonnet-5.5` by
default, a different family from the model under test). deepeval is a **dev** dependency (`[dependency-groups]
dev`), so the app and `requirements.txt` don't need it. The script sets `DEEPEVAL_TELEMETRY_OPT_OUT=1` and calls
`load_dotenv` before importing deepeval; keep that order. The README sections "Prompt and settings
experiments", "LLM-as-a-judge evaluation" and "LLM critique" document these results for the course review. Update
them when prompts or defaults change.

System prompts are the `.txt`/`.md` files in root `prompts/`. Each one appears in the Settings dropdown; the default
is `DEFAULT_PROMPT_FILE` in `app.py` (`system_prompt_few_shot.txt`, chosen by the LLM-as-a-judge run). If you rename a prompt file, update that
constant too. The defensive rules are not in these files (see "Defence against misuse" below).

There is no test suite and no lint config. Smoke-test headlessly with
`streamlit.testing.v1.AppTest.from_file("src/interview_practice_app_claude/app.py").run()` (check `at.exception`).
Clicking API buttons in tests makes paid OpenRouter calls. To test API paths offline, patch `llm_api.OpenAI` with a
factory that passes `http_client=httpx2.Client(transport=httpx2.MockTransport(handler))` (the SDK uses `httpx2`).

## Architecture

`app.py` puts its own folder on `sys.path`, so the modules import each other by bare name (`import llm_api`), not as
a package. All modules except `pdf_report.py` and `schemas.py` read settings directly from `st.session_state` (model names,
`max_tokens`, `reasoning_effort`, limits, `system_prompt_text`), so they only work inside a Streamlit run or with
`session_state` patched.

- `app.py`: configuration (model lists, `DEFAULTS`, questions, paths), `init_state()`, tabs 2, 3, 5, 6 and the sidebar
  (PDF export writes to `docs/`, which is gitignored because it contains CVs).
- `llm_api.py`: `client()` returns the official `openai.OpenAI` client pointed at OpenRouter's base URL, with
  `max_retries=0`. Every API call goes through `send(lambda: ...)`. It retries connection errors, timeouts, 429 and
  5xx after `RETRY_DELAYS` and turns every failure into an `AppError` via `api_error()` (`HTTP_ERRORS`, the 404
  guardrail case, and the 404 "no endpoint supports the requested parameters" case). The three calls are
  `chat.completions.create` (`llm_chat()`), `embeddings.create` (`similarity_embedding.py`) and
  `client().post("/images", cast_to=object)` for OpenRouter's own Images API (`image_generation.py`).
  OpenRouter-only parameters (`usage`, `reasoning`, `provider`) go in `extra_body`. Usage for `record()` comes from
  `response.usage.model_dump()`, which keeps OpenRouter's extra `cost` field. The module also holds system-prompt
  discovery from root `prompts/`, `ask()`/`ask_json()` and the coaching prompts.
- `langchain_backend.py`: the second chat backend (Settings → "LLM backend", key `llm_backend`, default
  "openai SDK"). `llm_chat()` builds the `ChatRequest`, runs the cost guard and then hands the same messages and
  parameters to `_langchain_chat()`. That function runs `ChatPromptTemplate(system + MessagesPlaceholder) |
  ChatOpenAI` (with `.with_structured_output(schema, method="json_schema", strict=True, include_raw=True)` for JSON)
  inside `send()`, and records usage from `response_metadata["token_usage"]`, which keeps `cost`.
  - Pass user text only as template **variables**, never as template text, or curly braces in documents break the
    template.
  - `ChatOpenAI` must keep `use_responses_api=False` (OpenRouter needs Chat Completions) and `max_retries=0`.
  - It sends `max_completion_tokens` instead of `max_tokens`, which the allowed models accept.
  - The module is imported lazily, so the SDK backend never loads LangChain.
  - Embeddings and images always use the SDK.
- `schemas.py`: Pydantic models, all based on `StrictModel` (`ConfigDict(extra="forbid")`), with a
  `Field(description=...)` on each field.
  - **Input:** `PromptConfig` (task, system prompt, language, max tokens) is validated in `ask()`. `ChatRequest`,
    `EmbeddingRequest` and `ImageRequest` are built before each call and sent with `**request.model_dump()`.
  - **Output:** `GapQuestions`, `OverallAssessment`, `Competencies`, `CompetencyScores`, `Roadmap`,
    `InterviewerGuidelines`, `InterviewTurn`, `InputCheck`, `TailoredCV` and `TailoredLetter`. The per-answer assessment (`ASSESS_TASK`) and the
    completeness check are still free-text Markdown.
    `ask_json(task, Schema)` sends `schemas.response_format(Schema)`, an OpenAI-style
    `{"type": "json_schema", "json_schema": {"strict": True, "schema": Schema.model_json_schema()}}`, plus
    `provider.require_parameters` so OpenRouter only routes to providers that support it. The answer is parsed with
    `Schema.model_validate_json()`. With `require_parameters`, any parameter the model doesn't support makes routing
    fail with 404 "No endpoints found that can handle the requested parameters". `llm_chat()` therefore checks
    `supports(model, param)`, which reads `supported_parameters` from the public catalog (cached 1 h), and leaves out
    `temperature` for models that don't accept it. The current reasoning models don't. Apply the same check to any
    new optional parameter.
  - State scales and lengths explicitly in descriptions (e.g. "an integer from 0 to 100, NOT a 1-10 scale",
    "one sentence of at most 30 words"): the open-weight `deepseek/deepseek-v4.1-flash` otherwise scored 1-10.
  - **Strict-schema rules:** every output field must be required (no defaults) and objects must forbid extra keys.
    Don't use `Field` constraints such as `ge`/`min_length` on output models, because they become schema keywords
    some providers reject. Put the rule in the `description` and enforce it with a validator that isn't part of the
    schema (`count(low, high)`, `clamp_0_100`). Field descriptions are the LLM's instructions, so the prompts no
    longer contain JSON examples.
  - **Other:** `ImageResponse` parses the Images API reply with `extra="ignore"`. `validation_error()` turns a
    `ValidationError` into an `AppError`. Results are stored in session state as plain dicts (`model_dump()`).
- `cost_tokens.py`: `AppError`, session usage counters, OpenRouter catalog prices (cached 1 h) and the cost UI parts.
- `info_acquisition.py`: document fields, PDF/DOCX/TXT extraction, `context()`/`answers_text()` and tab 1.
- `similarity_embedding.py`: chunking, embeddings + cosine similarity, radar chart.
- `cv_tailoring.py`: tab 4. Two `ask_json` calls (`TailoredCV`, `TailoredLetter`, both in the job description's
  language) built from `info.context()` only, never from interview answers. `cv_blocks()`/`letter_blocks()` turn
  the JSON into `(kind, text)` blocks that feed the Markdown preview and the DOCX (python-docx), PDF (ReportLab) and
  TXT downloads (passed as callables, so they're built on click). `ats_check()` is deterministic (no API call); its
  number check compares the output with the candidate's own documents. Results are stored with a `fingerprint()` of
  tab 1 to flag stale documents.
- `image_generation.py`: roadmap diagram via the Images API. `pdf_report.py`: ReportLab export.

### Cross-cutting rules

- **Every API call** must call `cost_tokens.guard(est_tokens, est_cost)` before the request and
  `cost_tokens.record(kind, model, usage, est_in, est_out)` after it. `record()` uses the response's `usage.cost`
  (actual) and otherwise catalog prices (estimated). An unknown price is `None`: show a warning, never invent prices.
- **Reasoning depth**: `REASONING_HEADROOM` tokens are added to `max_tokens` for Low/Medium/High because reasoning
  tokens count as output; limits and the price calculator include this headroom.
- **Output language**: every LLM prompt goes through `ask()`, which appends `language_rule()` (`OUTPUT_LANGUAGE` in
  `app.py`). Gap questions use the job description's language instead.
- **Role alignment**: the LLM extracts competencies, embeddings retrieve the closest CV/answer passages, then the
  LLM scores the evidence 0–100 (Strong ≥ 70, Partial 35–69, Missing < 35). The LLM score is the alignment score;
  similarity is only a retrieval hint shown for transparency. If embeddings fail, scoring continues with the LLM only.
- **Defence against misuse and prompt injection:** every system message must include `llm_api.GUARDRAILS`.
  `ask()` adds it after the selected prompt file, and the interviewer agent adds it after `INTERVIEWER_RULES`. Never rely on the
  files in `prompts/` for this. All user or document text must reach the LLM through `llm_api.wrap(tag, text)`, which
  wraps it in `<document>`, `<interview_question>`, `<candidate_answer>` or `<user_message>` and removes those tags
  from the text itself. When you add a new tag, list it in `DATA_TAGS` and in rule 4 of `GUARDRAILS`. Chat user turns
  are stored raw in the interview transcript and wrapped only in the request; the assess step appends
  `ANSWER_REMINDER` after the newest answer. Search-tool results are wrapped in `<document>` as well.
  Further layers:
  - `validate_system_prompt()`, called in `resolve_system_prompt()`, rejects prompt files that are empty, longer
    than 20k characters, contain data tags or match `OVERRIDE_PATTERN`. A rejected file falls back to
    `DEFAULT_SYSTEM` and Settings shows a warning. Keep new prompt files free of such phrases.
  - The LLM input check `screen_message()` (`schemas.InputCheck`, toggle `input_check`, on by default) classifies
    each answer to the AI interviewer first. A flagged message gets `SCREEN_REFUSAL`; if the check itself fails, the message
    goes through.
  - Length limits: `MAX_ANSWER_CHARS` (`app.py`, answers and interviewer input), `MAX_DOC_CHARS` (`info_acquisition.py`).
- **Job position type** (tab 1, key `job_role`): `JOB_ROLES` in `llm_api.py` holds the domain focus per role.
  `role_rule()` adds it to every system message, in `ask()` and in the interviewer agent. Changing it also triggers a new
  answer assessment.
- **Practice options** (tab 2, user-facing): `difficulty`, `persona` and `detail` map to the `DIFFICULTY`,
  `PERSONAS` and `DETAIL` texts in `llm_api.py`. `practice_rules(...)` turns them into prompt text for the gap
  questions, `ASSESS_TASK` (`{style}`) and the interviewer agent. `GUARDRAILS` rule 1 allows the interviewer role only
  when the system message switches it on (`INTERVIEWER_RULES`).
- **AI interviewer** (`interviewer_agent.py`, LangGraph; replaces the former chatbot on tab 2). Each turn runs the
  compiled graph once:
  - `plan`: `extract_competencies`.
  - `assess`: `ask_json(..., schemas.InterviewTurn)`. It scores the answer and picks follow_up, next_competency or
    finish. `MAX_QUESTIONS` and `MAX_FOLLOW_UPS` are enforced in code, and the agent finishes only when no
    competency is left.
  - `interviewer` ⇄ `tools` (`ToolNode`): two free keyword-search tools over the documents, at most
    `MAX_TOOL_ROUNDS` look-ups before it has to ask.
  - `finish`: closing statement.

  The state is plain data in `ss.interview`. There is no checkpointer: `messages` (the tool loop) starts empty every
  turn, and `answer()` returns a new state, so a failed turn keeps the old one. The tool-calling request is
  `llm_api.llm_with_tools()`, which always goes through LangChain (`bind_tools`) and shares the cost guard and usage
  recording via `_request_params()`. The nodes call `st.session_state` through `llm_api`; LangGraph runs them in the
  script thread, so this works.

  The "How the interviewer agent works" expander renders `interviewer_agent.DIAGRAM`, a hand-written Mermaid
  flowchart, with `st.mermaid_chart`. LangGraph's `draw_mermaid()` output did not render, so keep `DIAGRAM` in
  sync with `build_graph()` when you change nodes or edges.
- All results live in `st.session_state.results`. A failed step shows an error and keeps earlier results.

### Streamlit conventions

- All state is initialised in `init_state()`. Widgets read their values from those keys (no `value=`).
- Document extraction and clearing write the `{field}_text` widget key **inside an `on_click` callback**
  (`_document_cb`). That is the only safe way to set a widget's value programmatically. Gap-question answers are
  reset before their widgets are rendered in the same run, for the same reason.
- "Assess answers" only sends answers whose text, practice options (`style`) or `job_role` changed since their last
  assessment, then calls `st.rerun()` so the assessments appear under their questions.
- The project is pinned to Python 3.14, not 3.15: LangChain's dependency chain `langsmith` → `zstandard` has no
  Windows wheel for 3.15 and needs the MSVC build tools there. Don't raise the Python version without checking that
  `zstandard` installs from a wheel.
- Load the `developing-with-streamlit` skill for UI work. `.claude/skills/` and `.agents/skills/` hold symlinks
  into `.venv`, so the skill resolves only after `uv sync`.

## Git workflow

- Every commit, push and pull request made from Claude Code must credit Claude Code as author, and Claude must appear
  in the GitHub Contributors list:
  - **Commits with code Claude wrote:** make Claude Code the commit author, and credit the user with a trailer:
    `git commit --author="Claude Code <noreply@anthropic.com>"`, with the message ending in
    `Co-Authored-By: <git config user.name> <git config user.email>`. GitHub links `noreply@anthropic.com` to the
    account `claude`, which then counts as a contributor once the commits reach `main`. Co-author trailers alone don't
    count. The user stays the committer.
  - **Commits of the user's own changes** (e.g. prompt files they edited): keep the user as author and end the message
    with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.
  - **Pushes:** check `git log --format='%an | %(trailers:key=Co-Authored-By,valueonly)'` before pushing.
  - **Pull requests:** end the description with `🤖 Generated with [Claude Code](https://claude.com/claude-code)`
    and a line `Co-Authored-By: Claude Code <noreply@anthropic.com>`.
- Work happens on feature branches; pull requests target `main`. The remote is `origin` (GitHub); use the `gh` CLI.
- Don't commit `.env`, `.claude/settings.local.json` or `docs/` (exported PDFs with CV data); all are gitignored,
  as are `.vscode/` and deepeval's `.deepeval/` cache. `scripts/results/` is committed on purpose (README evidence).
