"""Centralized configuration loader for the EMSI Agentic AI & MCP project."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"

# Load .env from project root if present without overriding explicit env vars
load_dotenv(PROJECT_ROOT / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL_FAST = os.getenv("GROQ_MODEL_FAST", "openai/gpt-oss-20b").strip()
GROQ_MODEL_SMART = os.getenv("GROQ_MODEL_SMART", "openai/gpt-oss-120b").strip()
GROQ_MODEL_VISION = os.getenv("GROQ_MODEL_VISION", "qwen/qwen3.8-27b").strip()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()

MCP_DEMO_URL = os.getenv("MCP_DEMO_URL", "http://127.0.0.1:8001/mcp").strip()
MCP_SAV_URL = os.getenv("MCP_SAV_URL", "http://127.0.0.1:8002/mcp").strip()


def has_groq_key() -> bool:
    """Return True if a Groq API key is configured."""
    return bool(os.getenv("GROQ_API_KEY", "").strip() or GROQ_API_KEY)


def has_tavily_key() -> bool:
    """Return True if a Tavily API key is configured."""
    return bool(os.getenv("TAVILY_API_KEY", "").strip() or TAVILY_API_KEY)


def get_groq_llm(model: str | None = None, temperature: float = 0.0) -> ChatGroq:
    """Instantiate a ChatGroq client for the requested or default fast model."""
    api_key = os.getenv("GROQ_API_KEY", "").strip() or GROQ_API_KEY
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Set it in .env or in the environment."
        )
    chosen_model = model or GROQ_MODEL_FAST
    return ChatGroq(model=chosen_model, temperature=temperature, api_key=api_key)
