# Job interview preparation app

A Streamlit app that helps jobseekers prepare for a specific job interview. It uses large language models through
[OpenRouter](https://openrouter.ai) and combines them with embedding-based semantic similarity analysis.

## Features

| Tab | What it does |
|-----|--------------|
| **Information required** | Enter or upload (PDF, DOCX, TXT) the job description, CV and motivation letter, then edit the extracted text. Describe the topics where you are not an exact match. *Check information completeness* asks the LLM what is missing. |
| **Interview preparation** | Four standard questions plus three generated questions about your gaps. Each answer gets an assessment, recommendations, missing information, examples from your experience and an improved sample answer. An interview assistant chatbot keeps its history for the session and can be cleared. |
| **Overall assessment** | Summary, strengths, missing points, recommendations and technical points. A role alignment radar chart (Task 1…n) with a table of competencies, scores, evidence levels, evidence and preparation actions. A technical roadmap with a generated block-diagram image. Token and cost overview. **PDF export** of the whole session. |
| **About** | Purpose, target group and methodology. |
| **Settings** | Models, LLM parameters, system prompt, price calculator, session limits and connection test. |

## Installation

Requires Python 3.15.

```bash
# with uv (recommended)
uv sync

# or with pip
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Copy `.env.example` to `.env` in the project root and add your key from https://openrouter.ai/keys:

```
OPENROUTER_API_KEY=sk-or-...
```

The key is loaded with `python-dotenv` (`load_dotenv()` + `os.getenv("OPENROUTER_API_KEY")`). It is never shown
in the interface or asked for. `.env` is excluded from git.

## Running

```bash
uv run streamlit run src/interview_practice_app_claude/app.py
# or, after uv sync:
uv run interview-practice-app
# or, with pip:
streamlit run src/interview_practice_app_claude/app.py
```

## Project structure

```
prompts/                          system prompts (any .txt / .md file appears in Settings)
src/interview_practice_app_simple/
  __init__.py      console entry point (launches Streamlit)
  app.py           Streamlit interface: tabs, session state, callbacks
  config.py        model lists, defaults, questions, paths
  openrouter.py    API communication: chat, embeddings, images, error diagnostics, usage recording
  documents.py     PDF / DOCX / TXT text extraction
  prompts.py       system prompt discovery and task prompt templates
  similarity.py    competency extraction, embedding similarity, LLM evidence scoring, radar chart
  pricing.py       live model pricing from the OpenRouter catalog, token estimation
  session.py       session usage counters and limit enforcement
  report.py        PDF export
.env.example       required environment variables
requirements.txt   pip dependencies (pyproject.toml / uv.lock for uv)
```

## Configuration

### Models
Choose models in **Settings**. They are sent to OpenRouter by ID:

- **LLM:** `openai/gpt-6-luna` (default), `anthropic/claude-sonnet-5.5`, `openai/gpt-6.1-sol`
- **Embeddings:** `qwen/qwen3-embedding-8b` (default), `openai/text-embedding-3-small`, `openai/text-embedding-3-large`
- **Image generation:** `google/gemini-3.1-flash-image` (default), `black-forest-labs/flux.2-klein-4b`, `bytedance-seed/seedream-4.5`

To change the available options, edit the lists in `config.py`. Use **Test OpenRouter connection** to confirm
that the selected LLM is reachable. If a model returns `404 model-ignored-by-guardrail`, allow it in your
OpenRouter privacy/guardrail settings or select another model.

### LLM parameters
Temperature, maximum response tokens (per request), maximum session tokens and maximum session price (USD).

### System prompts
Every `.txt` and `.md` file in `prompts/` appears in the system prompt dropdown, and you can preview it there. The
selected prompt is used for answer assessments, the completeness check, the overall assessment and the chatbot.
Three prompts are included: zero-shot, chain-of-thought and few-shot. To add your own, drop a file into `prompts/`.

## Token tracking, limits and cost

- **Actual usage:** tokens (`usage.prompt_tokens`, `usage.completion_tokens`) and cost (`usage.cost`) are read from
  every OpenRouter response.
- **Estimated usage:** if a response has no usage data, tokens are estimated at ~4 characters per token and cost is
  computed from catalog prices. These amounts are shown separately as *estimated*.
- **Limits:** before each request the app estimates input tokens + maximum response tokens and the matching cost.
  It blocks the request if the session token or price limit would be exceeded. Image generation counts towards
  the price limit only.
- **Reset usage counters** (Settings) clears tokens and cost but keeps documents, answers and results.
- **Price calculator** (Settings) projects a session cost from live OpenRouter prices:
  requests × input tokens × input price + requests × max response tokens × output price + embedding tokens ×
  embedding price + one roadmap image. If a price is unavailable, it shows a warning instead of a number.

## How role alignment is assessed

1. The LLM extracts 6–8 competencies and responsibilities from the job description.
2. The competencies, the CV passages and the interview answers are embedded. Cosine similarity picks the top
   evidence passages for each competency.
3. The LLM reviews that evidence and classifies it as *strong* (70–100), *partial* (40–69) or *missing* (0–39).
   Similarity alone is never treated as proof of competence. It appears in the table only for transparency.

## Error handling

The app reports missing keys, invalid keys (401), missing credits (402), moderation blocks (403), unavailable or
guardrail-blocked models (404), rate limits (429), timeouts, provider outages (5xx), empty or truncated responses
and malformed JSON with clear messages. When a request fails, previously generated results are kept. If image
generation fails, the text roadmap is still shown.

## Implementation note

OpenRouter is called directly over its OpenAI-compatible REST API with `requests`. LangChain was evaluated but not
used: its dependency `langsmith` requires `zstandard`, which has no prebuilt wheel for Python 3.15 on Windows and
fails to build without the Microsoft C++ Build Tools.
