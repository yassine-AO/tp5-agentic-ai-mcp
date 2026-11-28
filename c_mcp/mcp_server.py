"""C.1 Small Python MCP server exposing exactly two read-only tools via Streamable HTTP."""

from __future__ import annotations

import json
from typing import Any

from mcp.server.fastmcp import FastMCP

from shared.config import DATA_DIR


def _load_fixtures() -> dict[str, Any]:
    with (DATA_DIR / "store_fixtures.json").open("r", encoding="utf-8") as f:
        return json.load(f)


mcp = FastMCP(
    "EMSI-Demo-MCP",
    host="127.0.0.1",
    port=8001,
    streamable_http_path="/mcp",
    stateless_http=True,
)


@mcp.tool()
def get_product_info(product_code: str) -> str:
    """Return read-only product specifications and stock status for a product code (e.g. PX-200, PX-100, SC-50)."""
    data = _load_fixtures()
    products = data.get("products", {})
    key = product_code.strip().upper()
    if key not in products:
        available = ", ".join(sorted(products.keys()))
        return f"Produit '{product_code}' inconnu. Références disponibles : {available}."
    p = products[key]
    return (
        f"{p['name']} ({key}) — Prix : {p['price_mad']} MAD, "
        f"Garantie : {p['warranty_months']} mois, Statut : {p['stock_status']}, "
        f"Consommable : {p['consumable']}."
    )


@mcp.tool()
def get_store_hours(city: str) -> str:
    """Return read-only opening hours for an EMSI Tech Store city (casablanca, rabat, marrakech)."""
    data = _load_fixtures()
    stores = data.get("stores", {})
    key = city.strip().lower()
    if key not in stores:
        available = ", ".join(sorted(stores.keys()))
        return f"Magasin introuvable pour '{city}'. Villes disponibles : {available}."
    s = stores[key]
    return f"{s['name']} : {s['hours']} (Tél : {s['phone']})."


if __name__ == "__main__":
    print("Starting EMSI-Demo-MCP on http://127.0.0.1:8001/mcp (Streamable HTTP)...")
    mcp.run(transport="streamable-http")
