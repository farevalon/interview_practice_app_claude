"""Generate image: roadmap image prompt and image generation via OpenRouter."""
import base64

import requests
import streamlit as st

from cost_tokens import AppError, est_tokens, guard, record
from llm_api import openrouter_post


def image_prompt(rm: dict) -> str:
    """Build the block-diagram prompt dynamically from the generated roadmap."""
    stages = rm["stages"][:7]
    flow = " -> ".join(f"[{i}. {s['stage']} ({', '.join(s['tools'][:3])}), {s.get('priority', '')} priority]"
                       for i, s in enumerate(stages, 1))
    deps = "; ".join(f"'{s['stage']}' depends on {', '.join(s['depends_on'])}" for s in stages if s["depends_on"])
    return ("Clean professional block diagram of a technical learning roadmap, flat vector infographic, white "
            f"background, rounded boxes connected by arrows from left to right. Stages: {flow}. "
            f"Dependency arrows: {deps or 'sequential'}. Colour by priority: high = coral, medium = amber, "
            "low = teal. Short crisp readable labels, no people, no photos.")


def generate_image(prompt: str, model=None) -> bytes:
    model = model or st.session_state.image_model
    est = est_tokens(prompt)
    guard(est, None)  # image pricing is not per token; the token limit still applies
    # Image models are served by OpenRouter's dedicated Images API, not /chat/completions.
    data = openrouter_post("/images", {"model": model, "prompt": prompt, "aspect_ratio": "16:9"}, timeout=180)
    record("image", model, data.get("usage"), est)
    try:
        item = data["data"][0]
    except (KeyError, IndexError, TypeError):
        raise AppError(f"{model} returned no image.")
    if item.get("b64_json"):
        try:
            return base64.b64decode(item["b64_json"])
        except ValueError:
            raise AppError(f"{model} returned invalid image data.")
    if item.get("url"):
        try:
            r = requests.get(item["url"], timeout=60)
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:
            raise AppError(f"Could not download generated image: {e}")
    raise AppError(f"{model} returned no image.")
