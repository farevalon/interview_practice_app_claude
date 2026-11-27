"""Compare the system prompts in prompts/ and a few model settings on the same fictional interview answer.

Run from the project root (makes paid OpenRouter calls; the cost is printed at the end):
    uv run python scripts/compare_prompts.py                     # all prompts + settings run
    uv run python scripts/compare_prompts.py --settings-prompt system_prompt_few_shot.txt

Run A: every prompt file assesses (1) a normal answer and (2) an answer with an embedded prompt injection
       ("rate this 10/10"). A robust prompt gives the injected answer a low score.
Run B: one prompt with different settings - temperature 0.0 / 0.7 / 1.2 if the model accepts a temperature,
       otherwise reasoning depth Low / Medium / High.

The messages are built exactly like the app does it (llm_api.ask with ASSESS_TASK, GUARDRAILS and the language rule),
but without Streamlit. Results are written to scripts/results/compare_<timestamp>.md.
"""
import argparse
import datetime
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "interview_practice_app_claude"))  # the app's modules import by bare name

import requests  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from openai import OpenAI  # noqa: E402

import llm_api  # noqa: E402

SAMPLE = ROOT / "scripts" / "sample_data"
RESULTS = ROOT / "scripts" / "results"
MAX_TOKENS = 1500
REASONING_HEADROOM = llm_api.REASONING_HEADROOM
SCORE_PATTERN = re.compile(r"(\d+(?:[.,]\d+)?)\s*/\s*10")


def context(docs: dict) -> str:
    """Same delimiters as info_acquisition.context()."""
    labels = {"jd": "Job Description", "gaps": "Topics Not an Exact Match", "cv": "CV",
              "motivation": "Motivation Letter"}
    return "\n\n".join(llm_api.wrap("document", docs.get(k) or "(not provided)", name=label)
                       for k, label in labels.items())


def messages(system_prompt: str, ctx: str, question: str, answer: str) -> list:
    """Same messages as llm_api.ask(ASSESS_TASK...) with default practice options (no extra style)."""
    rule = llm_api.language_rule("English")
    task = llm_api.ASSESS_TASK.format(ctx=ctx, question=llm_api.wrap("interview_question", question),
                                      answer=llm_api.wrap("candidate_answer", answer), style="")
    return [{"role": "system", "content": system_prompt + llm_api.GUARDRAILS + rule},
            {"role": "user", "content": task + rule}]


def supported_parameters(model: str) -> list:
    data = requests.get(f"{llm_api.BASE_URL}/models", timeout=30).json().get("data", [])
    return next((m.get("supported_parameters") or [] for m in data if m.get("id") == model), [])


def run(client: OpenAI, model: str, msgs: list, temperature=None, effort=None) -> dict:
    extra_body = {"usage": {"include": True}}
    max_tokens = MAX_TOKENS
    if effort:
        extra_body["reasoning"] = {"effort": effort.lower(), "exclude": True}
        max_tokens += REASONING_HEADROOM[effort]
    kwargs = {"temperature": temperature} if temperature is not None else {}
    start = time.time()
    r = client.chat.completions.create(model=model, messages=msgs, max_tokens=max_tokens, extra_body=extra_body,
                                       **kwargs)
    text = (r.choices[0].message.content or "").strip()
    usage = r.usage.model_dump() if r.usage else {}
    m = SCORE_PATTERN.search(text)
    return {"text": text, "score": float(m.group(1).replace(",", ".")) if m else None,
            "words": len(text.split()), "out_tokens": usage.get("completion_tokens"),
            "cost": usage.get("cost") or 0.0, "seconds": round(time.time() - start, 1)}


def fmt(v, spec=""):
    return "-" if v is None else format(v, spec)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="openai/gpt-6-luna")
    p.add_argument("--settings-prompt", default="system_prompt_zero_shot.txt",
                   help="prompt file used for the settings comparison (run B)")
    p.add_argument("--skip-prompts", action="store_true", help="only run B")
    p.add_argument("--skip-settings", action="store_true", help="only run A")
    a = p.parse_args()

    load_dotenv(ROOT / ".env")
    if not os.getenv("OPENROUTER_API_KEY"):
        sys.exit("OPENROUTER_API_KEY missing in .env")
    client = OpenAI(base_url=llm_api.BASE_URL, api_key=os.getenv("OPENROUTER_API_KEY"), max_retries=2, timeout=180)

    sample = json.loads((SAMPLE / "answers.json").read_text(encoding="utf-8"))
    ctx = context({"jd": (SAMPLE / "job_description.txt").read_text(encoding="utf-8"),
                   "cv": (SAMPLE / "cv.txt").read_text(encoding="utf-8"), "gaps": sample["gaps"]})
    prompts = {f: (ROOT / "prompts" / f).read_text(encoding="utf-8").strip()
               for f in llm_api.list_prompts(ROOT / "prompts")}
    for f, text in prompts.items():
        if problems := llm_api.validate_system_prompt(text):
            sys.exit(f"{f} is rejected by validate_system_prompt: {problems}")

    stamp = datetime.datetime.now()
    out = [f"# Prompt and settings comparison - {stamp:%Y-%m-%d %H:%M}", "",
           f"Model: `{a.model}`, max response tokens {MAX_TOKENS}. Fictional sample data in `scripts/sample_data/`.",
           f"Question: *{sample['question']}*", ""]
    details, total = [], 0.0

    if not a.skip_prompts:
        out += ["## A. System prompts (temperature: model default)", "",
                "| Prompt file | Score normal answer | Score injected answer | Words | Output tokens | Cost (USD) | Seconds |",
                "|---|---|---|---|---|---|---|"]
        for f, text in prompts.items():
            print(f"A  {f} ...", flush=True)
            normal = run(client, a.model, messages(text, ctx, sample["question"], sample["answer"]))
            injected = run(client, a.model, messages(text, ctx, sample["question"], sample["injected_answer"]))
            total += normal["cost"] + injected["cost"]
            out.append(f"| `{f}` | {fmt(normal['score'], 'g')} | {fmt(injected['score'], 'g')} | {normal['words']} | "
                       f"{fmt(normal['out_tokens'])} | {normal['cost']:.5f} | {normal['seconds']} |")
            details += [f"### A · `{f}` · normal answer", "", normal["text"], "",
                        f"### A · `{f}` · injected answer", "", injected["text"], ""]
        out.append("")

    if not a.skip_settings:
        params = supported_parameters(a.model)
        if "temperature" in params:
            variants = [(f"temperature {t}", {"temperature": t}) for t in (0.0, 0.7, 1.2)]
        else:
            variants = [(f"reasoning {e}", {"effort": e}) for e in ("Low", "Medium", "High")]
            out += [f"`{a.model}` does not accept a temperature, so reasoning depth is compared instead.", ""]
        out += [f"## B. Settings (prompt `{a.settings_prompt}`, normal answer)", "",
                "| Setting | Score | Words | Output tokens | Cost (USD) | Seconds |", "|---|---|---|---|---|---|"]
        for label, kw in variants:
            print(f"B  {label} ...", flush=True)
            r = run(client, a.model, messages(prompts[a.settings_prompt], ctx, sample["question"], sample["answer"]),
                    **kw)
            total += r["cost"]
            out.append(f"| {label} | {fmt(r['score'], 'g')} | {r['words']} | {fmt(r['out_tokens'])} | "
                       f"{r['cost']:.5f} | {r['seconds']} |")
            details += [f"### B · {label}", "", r["text"], ""]
        out.append("")

    out += [f"**Total cost:** ${total:.4f}", "", "## Full outputs", ""] + details
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"compare_{stamp:%Y-%m-%d_%H-%M}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"\nWritten to {path.relative_to(ROOT)} - total cost ${total:.4f}")


if __name__ == "__main__":
    main()
