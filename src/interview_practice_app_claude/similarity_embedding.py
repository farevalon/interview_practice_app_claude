"""Similarity and embedding: text chunking, embeddings via OpenRouter, cosine similarity, radar chart."""
import io
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from cost_tokens import AppError, est_tokens, guard, model_cost, record  # noqa: E402
from llm_api import openrouter_post  # noqa: E402


def split_text(text: str, size: int = 700, overlap: int = 100) -> list:
    """Split text into ~size-character chunks along paragraph/sentence boundaries, with a small overlap."""
    pieces = [p.strip() for p in re.split(r"\n\s*\n|(?<=[.!?])\s+", text or "") if p.strip()]
    chunks, cur = [], ""
    for p in pieces:
        if len(p) > size:  # very long sentence/paragraph -> hard split
            if cur:
                chunks.append(cur)
                cur = ""
            chunks += [p[i:i + size] for i in range(0, len(p), size - overlap)]
            continue
        if cur and len(cur) + len(p) + 1 > size:
            chunks.append(cur)
            tail = cur[-overlap:]
            cur = (tail[tail.find(" ") + 1:] if " " in tail else tail) + " " + p
        else:
            cur = f"{cur} {p}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def embed(texts, model=None) -> list:
    model = model or st.session_state.embed_model
    est = sum(est_tokens(t) for t in texts)
    guard(est, model_cost(model, est))
    data = openrouter_post("/embeddings", {"model": model, "input": texts})
    record("embedding", model, data.get("usage"), est)
    items = data.get("data")
    if not isinstance(items, list) or len(items) != len(texts):
        raise AppError(f"Unexpected embedding response from {model}.")
    try:
        return [it["embedding"] for it in sorted(items, key=lambda x: x.get("index", 0))]
    except (KeyError, TypeError, AttributeError):
        raise AppError(f"Embedding response from {model} has no vectors.")


def semantic_evidence(comps, cv: str, answers: str) -> list:
    """Per competency: best cosine similarity and the 3 closest CV/interview passages.
    Similarity is a retrieval hint only - the LLM judges actual competence."""
    chunks = [("CV", t) for t in split_text(cv)][:40] + [("Interview", t) for t in split_text(answers)][:20]
    if not chunks or not comps:
        return [{"similarity": None, "snippets": []} for _ in comps]
    v = np.array(embed([f"{c['name']}: {c['description']}" for c in comps] + [t for _, t in chunks]), dtype=float)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    sims = v[:len(comps)] @ v[len(comps):].T
    out = []
    for row in sims:
        top = row.argsort()[::-1][:3]
        out.append({"similarity": float(row[top[0]]), "snippets": [chunks[j] for j in top]})
    return out


def radar_png(labels, scores) -> bytes:
    ang = np.linspace(0, 2 * np.pi, len(scores), endpoint=False).tolist()
    ang += ang[:1]
    vals = list(scores) + [scores[0]]
    fig, ax = plt.subplots(figsize=(5.5, 5.5), subplot_kw={"polar": True})
    ax.plot(ang, vals, lw=2, color="#2563eb")
    ax.fill(ang, vals, alpha=0.25, color="#2563eb")
    ax.set_xticks(ang[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75, 100])
    ax.set_title("Role alignment (0-100)", pad=20)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()
