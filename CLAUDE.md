# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Requires Python 3.15 (`.python-version`) and `uv`.

```bash
uv sync                                                     # install deps into .venv
uv run streamlit run src/interview_practice_app_simple/app.py   # run the app
uv run interview-practice-app                               # same, via the console script
uv add <pkg>                                                # add a dependency; also update requirements.txt
```

There is no test suite. Smoke-test headlessly with `streamlit.testing.v1.AppTest.from_file("src/interview_practice_app_simple/app.py")`. Clicking API buttons in tests makes paid OpenRouter calls.

## Architecture

Streamlit UI (`app.py`) over small streamlit-free modules in `src/interview_practice_app_simple/`:

- `openrouter.py`: the single path to OpenRouter (`/chat/completions`, `/embeddings`, `/images`) via `requests`. Every method calls `Usage.check()` before the request (estimated tokens/cost vs. session limits → `LimitExceeded`) and `Usage.record()` after it. `record()` uses `usage.cost` from the response when it is present (actual) and otherwise uses catalog prices (estimated). All failures are turned into `APIError` with a user-facing message (`explain()` maps HTTP codes, including the 404 guardrail case).
- `pricing.py`: public OpenRouter catalog endpoints (no key needed), cached in-process for 1 h. It returns `None` when a price is unknown; callers must show a warning, never invent prices.
- `similarity.py`: role alignment. The LLM extracts competencies, embeddings rank CV chunks and answers per competency, then the LLM scores the evidence (0–100, strong/partial/missing). The LLM score is the alignment score, and similarity is shown only for transparency.
- `prompts.py`: discovers system prompts in root `prompts/` and builds all task prompts. Structured outputs are requested as JSON and parsed with `openrouter.parse_json`.
- `session.py` (`Usage` dataclass), `documents.py`, `report.py` (fpdf2, Latin-1 core fonts, so text is sanitised), `config.py` (model lists, defaults, questions).

### Streamlit conventions in `app.py`

- All state is initialised in `init_state()`. Widgets read their values from the keys created there (no `value=`).
- Document extraction writes into the `{field}_text` widget key **inside an `on_click` callback**. That is the only safe way to set a widget's value programmatically. Keep it that way.
- API calls go through `run(task, spinner)`. It shows the error and returns `None` without overwriting stored results.
- LangChain is intentionally not used. `langsmith` → `zstandard` cannot be built on Python 3.15/Windows without the MSVC build tools.
- Load the `developing-with-streamlit` skill for UI work. `.claude/skills/developing-with-streamlit` is a symlink into `.venv` and resolves only after `uv sync`.
