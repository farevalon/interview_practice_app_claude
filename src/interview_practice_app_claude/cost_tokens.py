"""Cost and amount of tokens: usage tracking, OpenRouter pricing, session limits and their UI parts."""
import pandas as pd
import requests
import streamlit as st

PRICING_URLS = ("https://openrouter.ai/api/v1/models", "https://openrouter.ai/api/v1/embeddings/models")
USAGE0 = dict(input=0, output=0, reasoning=0, embedding=0, calls=0, est_tokens=0, est_calls=0,
              cost_actual=0.0, cost_est=0.0, unpriced_calls=0)


class AppError(Exception):
    """User-facing error (API, parsing or session limit). Shared by all modules."""


def reset_usage():
    """Reset counters only - documents, answers and results are kept."""
    st.session_state.usage, st.session_state.models_used = dict(USAGE0), set()


def est_tokens(text) -> int:
    return max(1, len(str(text)) // 4)  # ~4 characters per token


def totals():
    u = st.session_state.usage
    return u["input"] + u["output"] + u["embedding"], u["cost_actual"] + u["cost_est"]


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_prices() -> dict:
    """{model: (input_usd_per_token, output_usd_per_token)}. Unknown models are absent - prices are never invented."""
    prices = {}
    for url in PRICING_URLS:
        try:
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            models = r.json().get("data", [])
        except (requests.RequestException, ValueError):
            continue
        for m in models:
            p = m.get("pricing") or {}
            try:
                price = float(p.get("prompt")), float(p.get("completion") or 0)
            except (TypeError, ValueError):
                continue
            if min(price) >= 0:  # negative = variable/router pricing
                prices[m.get("id")] = price
    return prices


def model_cost(model: str, tin: int, tout: int = 0):
    p = fetch_prices().get(model)
    return None if p is None else tin * p[0] + tout * p[1]


def guard(est_tok: int, est_cost):
    """Block a request before it is sent if it would exceed the session token or price limit."""
    ss, (tok, cost) = st.session_state, totals()
    if tok + est_tok > ss.max_session_tokens:
        raise AppError(f"Session token limit reached: {tok:,} used + ~{est_tok:,} for this request "
                       f"> limit {ss.max_session_tokens:,}. Raise the limit or reset usage in Settings.")
    if est_cost is not None and cost + est_cost > ss.max_session_usd:
        raise AppError(f"Session price limit reached: ${cost:.4f} used + ~${est_cost:.4f} for this request "
                       f"> limit ${ss.max_session_usd:.2f}. Raise the limit or reset usage in Settings.")


def record(kind: str, model: str, usage, est_in: int, est_out: int = 0):
    """Add one API call to the counters. Actual usage from the response is preferred; estimates are flagged."""
    u, usage = st.session_state.usage, usage if isinstance(usage, dict) else {}
    st.session_state.models_used.add(f"{kind}: {model}")
    u["calls"] += 1
    if actual := "prompt_tokens" in usage:
        tin, tout = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
    else:
        tin, tout = est_in, est_out
        u["est_tokens"] += tin + tout
        u["est_calls"] += 1
    if kind == "embedding":
        u["embedding"] += tin
    else:
        u["input"] += tin
        u["output"] += tout  # includes reasoning tokens (billed as output)
        if actual:
            u["reasoning"] += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    if usage.get("cost") is not None:
        u["cost_actual"] += float(usage["cost"])
    elif (c := model_cost(model, tin, tout)) is not None:
        u["cost_est"] += c
    else:
        u["unpriced_calls"] += 1


def usage_rows():
    u, (tok, cost) = st.session_state.usage, totals()
    return [("Input tokens", f"{u['input']:,}"), ("Output tokens", f"{u['output']:,}"),
            ("...of which reasoning tokens", f"{u['reasoning']:,}"),
            ("Embedding tokens", f"{u['embedding']:,}"), ("Total tokens", f"{tok:,}"), ("API calls", str(u["calls"])),
            ("...of which estimated (no usage data)", f"{u['est_tokens']:,} tokens in {u['est_calls']} calls"),
            ("Actual cost (reported by OpenRouter)", f"${u['cost_actual']:.4f}"),
            ("Estimated cost (from model pricing)", f"${u['cost_est']:.4f}"),
            ("Session cost total", f"${cost:.4f}"), ("Calls without any price data", str(u["unpriced_calls"])),
            ("Models used", ", ".join(sorted(st.session_state.models_used)) or "-")]


# ---------------------------------------------------------------- UI parts
def render_cost_settings(default_input_tokens: int, default_embedding_tokens: int, reasoning_headroom: int = 0):
    """Settings tab: price calculator (projection) and session usage limits."""
    ss, (tok, cost) = st.session_state, totals()
    st.subheader("Session price calculator (projection)")
    if st.button("Refresh OpenRouter pricing"):
        fetch_prices.clear()
    c = st.columns(3)
    n = c[0].number_input("Expected LLM requests", 1, 500, 15)
    tin = c[1].number_input("Avg. input tokens per request", 100, 1_000_000, default_input_tokens)
    emb = c[2].number_input("Embedding tokens", 0, 5_000_000, default_embedding_tokens)
    out_tokens = ss.max_tokens + reasoning_headroom
    pl, pe = fetch_prices().get(ss.llm_model), fetch_prices().get(ss.embed_model)
    for model, price in ((ss.llm_model, pl), (ss.embed_model, pe)):
        if price is None:
            st.warning(f"No OpenRouter pricing found for {model} - its costs cannot be projected.")
    parts = {"Input cost": pl and n * tin * pl[0], "Output cost": pl and n * out_tokens * pl[1],
             "Embedding cost": pe and emb * pe[0]}
    known = [x for x in parts.values() if x is not None]
    parts["Projected total" + ("" if len(known) == 3 else " (partial)")] = sum(known) if known else None
    for col, (label, x) in zip(st.columns(4), parts.items()):
        col.metric(label, "n/a" if x is None else f"${x:.4f}")
    if pl:
        st.caption(f"{ss.llm_model}: ${pl[0] * 1e6:.3f} / 1M input, ${pl[1] * 1e6:.3f} / 1M output tokens. Output "
                   f"assumes the maximum of {out_tokens:,} tokens per request (answer {ss.max_tokens:,} + reasoning "
                   f"{reasoning_headroom:,}, worst case). Image generation is billed separately. "
                   f"Actual cost so far: ${cost:.4f} (see Overall Assessment).")

    st.divider()
    st.subheader("Session usage limits")
    c1, c2 = st.columns(2)
    c1.progress(min(tok / max(ss.max_session_tokens, 1), 1.0), f"Tokens: {tok:,} / {ss.max_session_tokens:,}")
    c2.progress(min(cost / ss.max_session_usd, 1.0) if ss.max_session_usd else 1.0,
                f"Cost: ${cost:.4f} / ${ss.max_session_usd:.2f}")
    if tok >= ss.max_session_tokens or cost >= ss.max_session_usd:
        st.warning("A session limit has been reached - new API requests are blocked.")
    st.button("Reset session usage and costs", on_click=reset_usage,
              help="Documents, answers and assessment results are kept.")


def render_usage_overview():
    u, (tok, cost) = st.session_state.usage, totals()
    st.subheader("Token consumption and session cost")
    metrics = [("Input tokens", f"{u['input']:,}"), ("Output tokens", f"{u['output']:,}"),
               ("Embedding tokens", f"{u['embedding']:,}"), ("Total tokens", f"{tok:,}"), ("API calls", u["calls"]),
               ("Actual cost (USD)", f"${u['cost_actual']:.4f}"), ("Estimated cost (USD)", f"${u['cost_est']:.4f}"),
               ("Session total (USD)", f"${cost:.4f}")]
    for col, (label, value) in zip(st.columns(4) + st.columns(4), metrics):
        col.metric(label, value)
    with st.expander("Details"):
        st.table(pd.DataFrame(usage_rows(), columns=["Metric", "Value"]).set_index("Metric"))
    st.caption("Actual = token counts and cost reported by OpenRouter in the API response. Estimated = calculated from "
               "OpenRouter model pricing (or ~4 characters/token when no usage data was returned).")
