"""Tools for Part A LangChain demos (fixtures, RAG, web search, controlled Python REPL)."""

from __future__ import annotations

import json
from typing import Any

from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from langchain_experimental.tools import PythonREPLTool

from shared.config import DATA_DIR, TAVILY_API_KEY, has_tavily_key
from shared.rag import search_manual


def _load_store_fixtures() -> dict[str, Any]:
    with (DATA_DIR / "store_fixtures.json").open("r", encoding="utf-8") as f:
        return json.load(f)


@tool
def get_store_hours(city: str) -> str:
    """Return opening hours for an EMSI Tech Store in the given city (casablanca, rabat, marrakech)."""
    data = _load_store_fixtures()
    stores = data.get("stores", {})
    key = city.strip().lower()
    if key not in stores:
        available = ", ".join(sorted(stores.keys()))
        return f"Magasin introuvable pour '{city}'. Villes disponibles : {available}."
    store = stores[key]
    return f"{store['name']} : {store['hours']} (Tél: {store['phone']})"


@tool
def search_px200_manual(query: str) -> str:
    """Search the PX-200 printer user manual for troubleshooting, LEDs, paper jams, or ink."""
    return search_manual(query, top_k=3)


@tool
def risky_inventory_lookup(sku: str) -> str:
    """Look up SKU stock; raises ValueError on unknown or restricted SKUs to demo error handling."""
    if sku.strip().upper() == "INVALID-SKU":
        raise ValueError("SKU 'INVALID-SKU' inexistant dans le catalogue EMSI.")
    return f"SKU {sku.upper()} : 12 unités disponibles en entrepôt."


def get_duckduckgo_tool() -> DuckDuckGoSearchRun:
    """Return a DuckDuckGo web search tool."""
    return DuckDuckGoSearchRun()


def get_tavily_tool():
    """Return a configured TavilySearch tool if TAVILY_API_KEY is set, else raise RuntimeError."""
    if not has_tavily_key():
        raise RuntimeError(
            "TAVILY_API_KEY is not configured. Set it in .env to run live Tavily search."
        )
    from langchain_tavily import TavilySearch

    return TavilySearch(max_results=2, tavily_api_key=TAVILY_API_KEY)


def get_controlled_python_repl() -> PythonREPLTool:
    """Return PythonREPLTool for local-only, human-approved arithmetic demos."""
    return PythonREPLTool()
