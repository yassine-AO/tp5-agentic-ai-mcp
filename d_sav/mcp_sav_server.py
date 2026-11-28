"""D.2 Multimodal RAG MCP server exposing `rag_multimodal` over Streamable HTTP."""

from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from shared.config import GROQ_API_KEY, GROQ_MODEL_VISION, IMAGES_DIR
from shared.rag import get_retriever

mcp = FastMCP(
    "EMSI-SAV-MCP",
    host="127.0.0.1",
    port=8002,
    streamable_http_path="/mcp",
    stateless_http=True,
)


def resolve_image_path(image_ref: str) -> Path | None:
    """Resolve an image reference (e.g. 'img_px200_01') to an existing image file."""
    ref = image_ref.strip()
    if not ref:
        return None
    candidates = [
        IMAGES_DIR / ref,
        IMAGES_DIR / f"{ref}.png",
        IMAGES_DIR / f"{ref}.jpg",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def describe_image_with_groq_vision(image_path: Path, user_question: str) -> str:
    """Call Groq Vision model to describe the pictogram/photo visually."""
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY manquante pour l'analyse visuelle.")
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    prompt = (
        "Analyse cette photo liée à une imprimante. Décris précisément les éléments visuels "
        "observés en français (couleurs des voyants, formes géométriques, icônes comme une "
        "feuille froissée, un triangle d'avertissement, une goutte d'encre, etc.). "
        f"Contexte utilisateur : {user_question}"
    )
    payload = {
        "model": GROQ_MODEL_VISION,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": 220,
    }
    for attempt in range(4):
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
                "User-Agent": "python-urllib",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < 3:
                time.sleep(6.0 * (attempt + 1))
                continue
            raise
    raise RuntimeError("Échec Groq Vision après plusieurs tentatives.")


@mcp.tool()
def rag_multimodal(question: str, image_ref: str = "") -> str:
    """
    Recherche documentaire multimodale pour l'imprimante PX-200.
    - Si `image_ref` est fourni (ex: 'img_px200_01'), résout l'image réelle,
      l'analyse via Groq Vision, puis interroge le manuel PX-200.
    - Sinon, effectue une recherche textuelle dans le manuel PX-200.
    """
    visual_description = ""
    if image_ref and image_ref.strip():
        img_path = resolve_image_path(image_ref)
        if img_path is None:
            return (
                f"IMAGE_INTROUVABLE: L'image référencée '{image_ref}' est introuvable "
                f"dans {IMAGES_DIR}. Impossible d'analyser le pictogramme."
            )
        visual_description = describe_image_with_groq_vision(img_path, question)
        combined_query = f"{question} {visual_description}"
    else:
        combined_query = question

    retriever = get_retriever()
    hits = retriever.search(combined_query, top_k=3, min_score=0.05)
    evidence = retriever.format_results(hits)

    parts = []
    if visual_description:
        parts.append(f"Observation visuelle ({image_ref} via {GROQ_MODEL_VISION}) : {visual_description}")
    parts.append(evidence)
    return "\n\n".join(parts)


if __name__ == "__main__":
    print("Starting EMSI-SAV-MCP on http://127.0.0.1:8002/mcp (Streamable HTTP)...")
    mcp.run(transport="streamable-http")
