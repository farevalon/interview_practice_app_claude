"""Similarity and embedding: text chunking, embeddings via OpenRouter, cosine similarity, radar chart."""
import io
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from cost_tokens import AppError, est_tokens, guard, model_cost, record  # noqa: E402
import schemas  # noqa: E402
from llm_api import client, send  # noqa: E402


def split_text(text: str, size: int = 700) -> list:
    """Group paragraphs/sentences into chunks of up to ~size characters; longer pieces are hard-split."""
    pieces = [p[i:i + size] for p in map(str.strip, re.split(r"\n\s*\n|(?<=[.!?])\s+", text or ""))
              for i in range(0, len(p), size)]
    chunks, cur = [], ""
    for p in pieces:
        if cur and len(cur) + len(p) >= size:
            chunks.append(cur)
            cur = ""
        cur = f"{cur} {p}".strip()
    return chunks + [cur] if cur else chunks


def semantic_evidence(comps, cv: str, answers: str) -> list:
    """Per competency: best cosine similarity and the 3 closest CV/interview passages.
    Similarity is a retrieval hint only - the LLM judges actual competence."""
    chunks = [("CV", t) for t in split_text(cv)][:40] + [("Interview", t) for t in split_text(answers)][:20]
    if not chunks:
        return [{"similarity": None, "snippets": []} for _ in comps]
    model = st.session_state.embed_model
    texts = [f"{c['name']}: {c['description']}" for c in comps] + [t for _, t in chunks]
    est = sum(est_tokens(t) for t in texts)
    guard(est, model_cost(model, est))
    request = schemas.EmbeddingRequest(
        model=model,
        input=texts,
    )
    response = send(lambda: client().embeddings.create(**request.model_dump()))
    record("embedding", model, response.usage and response.usage.model_dump(), est)
    try:
        v = np.array([d.embedding for d in sorted(response.data, key=lambda d: d.index)], dtype=float)
    except (TypeError, AttributeError, ValueError):
        v = None
    if v is None or len(v) != len(texts):
        raise AppError(f"Unexpected embedding response from {model}.")
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    sims = v[:len(comps)] @ v[len(comps):].T
    return [{"similarity": float(row.max()), "snippets": [chunks[j] for j in row.argsort()[::-1][:3]]} for row in sims]


def radar_png(labels, scores) -> bytes:
    ang = np.linspace(0, 2 * np.pi, len(scores), endpoint=False).tolist()
    ang, vals = ang + ang[:1], list(scores) + [scores[0]]
    fig, ax = plt.subplots(figsize=(5.5, 5.5), subplot_kw={"polar": True})
    ax.plot(ang, vals, lw=2, color="#2563eb")
    ax.fill(ang, vals, alpha=0.25, color="#2563eb")
    ax.set_xticks(ang[:-1], labels, fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75, 100])
    ax.set_title("Role alignment (0-100)", pad=20)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()
