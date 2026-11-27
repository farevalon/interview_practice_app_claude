"""Cost and amount of tokens: usage tracking, OpenRouter pricing, session limits and their UI parts."""
import pandas as pd
import requests
import streamlit as st

PRICING_URLS = ("https://openrouter.ai/api/v1/models", "https://openrouter.ai/api/v1/embeddings/models")


class AppError(Exception):
    """User-facing error (API, parsing or session limit). Shared by all modules."""


# ---------------------------------------------------------------- usage counters
def _usage0():
    return dict(input=0, output=0, reasoning=0, embedding=0, calls=0, est_tokens=0, est_calls=0,
                cost_actual=0.0, cost_est=0.0, unpriced_calls=0)


def init_usage():
    st.session_state.setdefault("usage", _usage0())
    st.session_state.setdefault("models_used", set())


def reset_usage():
    """Reset counters only - documents, answers and results are kept."""
    st.session_state.usage = _usage0()
    st.session_state.models_used = set()


def est_tokens(text) -> int:
    return max(1, len(str(text)) // 4)  # ~4 characters per token


def totals():
    u = st.session_state.usage
    return u["input"] + u["output"] + u["embedding"], u["cost_actual"] + u["cost_est"]


def guard(est_tok: int, est_cost):
    """Block a request before it is sent if it would exceed the session token or price limit."""
    ss = st.session_state
    tok, cost = totals()
    if tok + est_tok > ss.max_session_tokens:
        raise AppError(f"Session token limit reached: {tok:,} used + ~{est_tok:,} for this request "
                       f"> limit {ss.max_session_tokens:,}. Raise the limit or reset usage in Settings.")
    if est_cost is not None and cost + est_cost > ss.max_session_usd:
        raise AppError(f"Session price limit reached: ${cost:.4f} used + ~${est_cost:.4f} for this request "
                       f"> limit ${ss.max_session_usd:.2f}. Raise the limit or reset usage in Settings.")


def record(kind: str, model: str, usage, est_in: int, est_out: int = 0):
    """Add one API call to the counters. Actual usage from the response is preferred; estimates are flagged."""
    ss, usage = st.session_state, usage if isinstance(usage, dict) else {}
    u = ss.usage
    u["calls"] += 1
    ss.models_used.add(f"{kind}: {model}")
    actual = "prompt_tokens" in usage
    tin = int(usage.get("prompt_tokens") or 0) if actual else est_in
    tout = int(usage.get("completion_tokens") or 0) if actual else est_out
    if not actual:
        u["est_tokens"] += tin + tout
        u["est_calls"] += 1
    if kind == "embedding":
        u["embedding"] += tin
    else:
        u["input"] += tin
        u["output"] += tout  # includes reasoning tokens (billed as output)
        details = usage.get("completion_tokens_details") or {}
        u["reasoning"] += int(details.get("reasoning_tokens") or 0) if isinstance(details, dict) else 0
    if usage.get("cost") is not None:
        u["cost_actual"] += float(usage["cost"])
    else:
        c = model_cost(model, tin, tout)
        if c is None:
            u["unpriced_calls"] += 1
        else:
            u["cost_est"] += c


def usage_rows():
    u = st.session_state.usage
    tok, cost = totals()
    return [("Input tokens", f"{u['input']:,}"), ("Output tokens", f"{u['output']:,}"),
            ("...of which reasoning tokens", f"{u['reasoning']:,}"),
            ("Embedding tokens", f"{u['embedding']:,}"), ("Total tokens", f"{tok:,}"), ("API calls", str(u["calls"])),
            ("...of which estimated (no usage data)", f"{u['est_tokens']:,} tokens in {u['est_calls']} calls"),
            ("Actual cost (reported by OpenRouter)", f"${u['cost_actual']:.4f}"),
            ("Estimated cost (from model pricing)", f"${u['cost_est']:.4f}"),
            ("Session cost total", f"${cost:.4f}"), ("Calls without any price data", str(u["unpriced_calls"])),
            ("Models used", ", ".join(sorted(st.session_state.models_used)) or "-")]


# ---------------------------------------------------------------- pricing (USD per token)
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_prices() -> dict:
    prices = {}
    for url in PRICING_URLS:
        try:
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            for m in r.json().get("data", []):
                p = m.get("pricing") or {}
                try:
                    pin, pout = float(p.get("prompt")), float(p.get("completion") or 0)
                except (TypeError, ValueError):
                    continue
                if pin >= 0 and pout >= 0:  # negative = variable/router pricing
                    prices[m["id"]] = (pin, pout)
        except (requests.RequestException, ValueError, KeyError):
            continue
    return prices


def model_price(model: str):
    """(input_usd_per_token, output_usd_per_token) or None if unknown - never invented."""
    return fetch_prices().get(model)


def model_cost(model: str, tin: int, tout: int = 0):
    p = model_price(model)
    return None if p is None else tin * p[0] + tout * p[1]


# ---------------------------------------------------------------- UI parts
def _fmt(x):
    return "n/a" if x is None else f"${x:.4f}"


def render_calculator(default_input_tokens: int, default_embedding_tokens: int, reasoning_headroom: int = 0):
    ss = st.session_state
    st.subheader("Session price calculator (projection)")
    if st.button("Refresh OpenRouter pricing"):
        fetch_prices.clear()
    c = st.columns(3)
    n = c[0].number_input("Expected LLM requests", 1, 500, 15)
    tin = c[1].number_input("Avg. input tokens per request", 100, 1_000_000, default_input_tokens)
    emb = c[2].number_input("Embedding tokens", 0, 5_000_000, default_embedding_tokens)
    pl, pe = model_price(ss.llm_model), model_price(ss.embed_model)
    if pl is None:
        st.warning(f"No OpenRouter pricing found for {ss.llm_model} - LLM costs cannot be projected.")
    if pe is None:
        st.warning(f"No OpenRouter pricing found for {ss.embed_model} - embedding costs cannot be projected.")
    cin = n * tin * pl[0] if pl else None
    cout = n * (ss.max_tokens + reasoning_headroom) * pl[1] if pl else None
    cemb = emb * pe[0] if pe else None
    parts = [x for x in (cin, cout, cemb) if x is not None]
    m = st.columns(4)
    m[0].metric("Input cost", _fmt(cin))
    m[1].metric("Output cost", _fmt(cout))
    m[2].metric("Embedding cost", _fmt(cemb))
    m[3].metric("Projected total" + ("" if len(parts) == 3 else " (partial)"), _fmt(sum(parts)) if parts else "n/a")
    if pl:
        st.caption(f"{ss.llm_model}: ${pl[0] * 1e6:.3f} / 1M input, ${pl[1] * 1e6:.3f} / 1M output tokens. Output "
                   f"assumes the maximum of {ss.max_tokens + reasoning_headroom:,} tokens per request (answer "
                   f"{ss.max_tokens:,} + reasoning {reasoning_headroom:,}, worst case). Image generation is "
                   f"billed separately. Actual cost so far: ${totals()[1]:.4f} (see Overall Assessment).")


def render_limits():
    ss = st.session_state
    st.subheader("Session usage limits")
    tok, cost = totals()
    c1, c2 = st.columns(2)
    c1.progress(min(tok / max(ss.max_session_tokens, 1), 1.0), f"Tokens: {tok:,} / {ss.max_session_tokens:,}")
    c2.progress(min(cost / ss.max_session_usd, 1.0) if ss.max_session_usd else 1.0,
                f"Cost: ${cost:.4f} / ${ss.max_session_usd:.2f}")
    if tok >= ss.max_session_tokens or cost >= ss.max_session_usd:
        st.warning("A session limit has been reached - new API requests are blocked.")
    st.button("Reset session usage and costs", on_click=reset_usage,
              help="Documents, answers and assessment results are kept.")


def render_usage_overview():
    st.subheader("Token consumption and session cost")
    u = st.session_state.usage
    tok, cost = totals()
    c = st.columns(4)
    c[0].metric("Input tokens", f"{u['input']:,}")
    c[1].metric("Output tokens", f"{u['output']:,}", help=f"Including {u['reasoning']:,} reasoning tokens")
    c[2].metric("Embedding tokens", f"{u['embedding']:,}")
    c[3].metric("Total tokens", f"{tok:,}")
    c = st.columns(4)
    c[0].metric("API calls", u["calls"])
    c[1].metric("Actual cost (USD)", f"${u['cost_actual']:.4f}")
    c[2].metric("Estimated cost (USD)", f"${u['cost_est']:.4f}")
    c[3].metric("Session total (USD)", f"${cost:.4f}")
    with st.expander("Details"):
        st.table(pd.DataFrame(usage_rows(), columns=["Metric", "Value"]).set_index("Metric"))
    st.caption("Actual = token counts and cost reported by OpenRouter in the API response. Estimated = calculated from "
               "OpenRouter model pricing (or ~4 characters/token when no usage data was returned).")
