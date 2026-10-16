"""Short per-object descriptions.

Default: a deterministic template from label + category + view count + interaction (no LLM).
Optional (`run --describe`): ask Claude for one sentence per object, if the `anthropic`
package is installed and credentials are configured (ANTHROPIC_API_KEY or `ant auth login`).
Any failure falls back to the template, so the pipeline never depends on the network.
"""
from __future__ import annotations

import os

INTERACT_HINT = {
    "toggle": "Can be switched on/off in VR.",
    "grab": "Can be picked up in VR.",
    "info": "Select it for details.",
}

CATEGORY_NOUN = {
    "furniture": "furniture", "electronics": "electronic equipment", "fixture": "fixture",
    "structure": "part of the building", "safety": "safety equipment", "signage": "signage",
    "storage": "storage", "personal": "personal item", "decor": "decor", "plumbing": "plumbing fixture",
    "appliance": "appliance",
}


def template_description(label: str, category: str, interact: str, n_views: int, score: float) -> str:
    noun = CATEGORY_NOUN.get(category, category)
    conf = "high" if score >= 0.5 else "medium" if score >= 0.3 else "low"
    art = "An" if label[:1].lower() in "aeiou" else "A"
    return (f"{art} {label} ({noun}), seen in {n_views} view{'s' if n_views != 1 else ''} "
            f"with {conf} detector confidence ({score:.2f}). {INTERACT_HINT.get(interact, '')}").strip()


def llm_descriptions(objects: list[dict], scene_name: str = "an indoor room") -> dict[str, str]:
    """Return {object id: sentence}. Empty dict if the LLM path is unavailable."""
    try:
        import anthropic
    except ImportError:
        print("[describe] `anthropic` not installed; using template descriptions")
        return {}
    model = os.environ.get("NAMMA_DESCRIBE_MODEL", "claude-opus-5-5")
    client = anthropic.Anthropic()
    out: dict[str, str] = {}
    for o in objects:
        prompt = (
            f"Write one short, plain sentence (max 20 words) describing a '{o['label']}' "
            f"(category: {o['category']}) found in {scene_name}, for a visitor exploring a 3D digital "
            f"twin. It was detected in {len(o['views'])} camera views. Don't invent brand names or "
            "details you can't know. Reply with the sentence only.")
        try:
            r = client.beta.messages.create(
                model=model, max_tokens=2000,
                output_config={"effort": "low"},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                messages=[{"role": "user", "content": prompt}],
            )
            if r.stop_reason == "refusal":
                continue
            text = "".join(b.text for b in r.content if b.type == "text").strip()
            if text:
                out[o["id"]] = text
        except Exception as e:  # network, auth, rate limit: fall back silently per object
            print(f"[describe] {o['id']}: {type(e).__name__}: {e}; using template")
            if isinstance(e, getattr(anthropic, "AuthenticationError", ())):
                break
    return out
