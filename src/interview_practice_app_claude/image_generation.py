"""Generate image: roadmap block diagram via OpenRouter's Images API."""
import base64

import requests
import streamlit as st
from pydantic import ValidationError

import schemas
from cost_tokens import AppError, est_tokens, guard, record
from llm_api import client, send, validation_error


def roadmap_image(rm: dict) -> bytes:
    """Build the block-diagram prompt from the generated roadmap and return the generated image (bytes)."""
    model, stages = st.session_state.image_model, rm["stages"][:7]
    flow = " -> ".join(f"[{i}. {s['stage']} ({', '.join(s['tools'][:3])}), {s.get('priority', '')} priority]"
                       for i, s in enumerate(stages, 1))
    deps = "; ".join(f"'{s['stage']}' depends on {', '.join(s['depends_on'])}" for s in stages if s["depends_on"])
    prompt = ("Clean professional block diagram of a technical learning roadmap, flat vector infographic, white "
              f"background, rounded boxes connected by arrows from left to right. Stages: {flow}. "
              f"Dependency arrows: {deps or 'sequential'}. Colour by priority: high = coral, medium = amber, "
              "low = teal. Short crisp readable labels, no people, no photos.")
    est = est_tokens(prompt)
    guard(est, None)  # image pricing is not per token; the token limit still applies
    request = schemas.ImageRequest(
        model=model,
        prompt=prompt,
        aspect_ratio="16:9",
    )
    # Image models are served by OpenRouter's own Images API (not /chat/completions). The OpenAI client has no
    # method for it, so its generic post() returns the raw JSON, which is validated with schemas.ImageResponse.
    raw = send(lambda: client(timeout=180).post("/images", cast_to=object, body=request.model_dump()))
    record("image", model, raw.get("usage") if isinstance(raw, dict) else None, est)
    try:
        item = schemas.ImageResponse.model_validate(raw).data[0]
    except ValidationError as e:
        raise validation_error(e, f"{model} returned no usable image")
    try:
        if item.b64_json:
            return base64.b64decode(item.b64_json)
        if item.url:
            r = requests.get(item.url, timeout=60)
            r.raise_for_status()
            return r.content
    except (ValueError, requests.RequestException) as e:
        raise AppError(f"{model} returned an unusable image: {e}")
    raise AppError(f"{model} returned no image.")
