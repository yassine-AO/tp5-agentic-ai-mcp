"""Offline automated tests for routing, TF-IDF RAG, read-only warranty, and MCP."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage
from langchain_mcp_adapters.client import MultiServerMCPClient

from a_langchain.middlewares import keyword_guardrail
from a_langchain.tools import get_store_hours, get_tavily_tool, risky_inventory_lookup
from b_langgraph.basic_graph import graph as basic_graph
from d_sav.mcp_sav_server import rag_multimodal, resolve_image_path
from d_sav.orchestrator import run_sav_request
from d_sav.tools import DEFAULT_WARRANTY_PATH, lookup_warranty_status
from shared.config import MCP_DEMO_URL, PROJECT_ROOT
from shared.rag import ManualRetriever


def test_basic_graph_both_branches():
    out_tech = basic_graph.invoke(
        {"question": "Bourrage papier sur PX-200", "category": "", "answer": "", "steps": []}
    )
    assert out_tech["category"] == "technique"
    assert out_tech["steps"] == ["classify", "tech_node", "finalize"]

    out_gen = basic_graph.invoke(
        {"question": "Bonjour, quels sont vos horaires ?", "category": "", "answer": "", "steps": []}
    )
    assert out_gen["category"] == "general"
    assert out_gen["steps"] == ["classify", "general_node", "finalize"]


def test_tfidf_retrieval_and_metadata():
    retriever = ManualRetriever()
    hits = retriever.search("bourrage papier triangle orange", top_k=2)
    assert len(hits) >= 1
    assert hits[0]["page"] == 3
    assert "Fig. 3." in hits[0]["figure"]
    assert "PX-200" in hits[0]["manual_title"]

    empty_hits = retriever.search("recette de tarte aux pommes chocolat", top_k=2)
    assert empty_hits == []
    assert "AUCUNE_EVIDENCE" in retriever.format_results(empty_hits)


def test_warranty_lookup_read_only():
    before_bytes = Path(DEFAULT_WARRANTY_PATH).read_bytes()

    res_valid = lookup_warranty_status("PX200-0042", today=date(2026, 11, 28))
    assert res_valid["found"] is True
    assert res_valid["in_warranty"] is True
    assert res_valid["expiry_date"] == "2027-11-15"

    res_expired = lookup_warranty_status("PX200-0010", today=date(2026, 11, 28))
    assert res_expired["found"] is True
    assert res_expired["in_warranty"] is False

    res_unknown = lookup_warranty_status("PX200-9999", today=date(2026, 11, 28))
    assert res_unknown["found"] is False

    after_bytes = Path(DEFAULT_WARRANTY_PATH).read_bytes()
    assert before_bytes == after_bytes


def test_multimodal_image_changes_retrieved_figure():
    assert resolve_image_path("img_px200_01") is not None
    assert resolve_image_path("img_px200_02") is not None
    assert resolve_image_path("img_inexistant") is None

    def fake_vision(img_path: Path, _q: str) -> str:
        if "01" in img_path.name:
            return "triangle orange avertissement feuille froissee bourrage papier"
        return "goutte encre bleu clignotant cartouche"

    with patch("d_sav.mcp_sav_server.describe_image_with_groq_vision", side_effect=fake_vision):
        out1 = rag_multimodal("Que signifie ce pictogramme ?", "img_px200_01")
        out2 = rag_multimodal("Que signifie ce pictogramme ?", "img_px200_02")

    assert "Fig. 3.1" in out1
    assert "Fig. 4.1" in out2
    assert out1 != out2


def test_sav_orchestrator_routing_mocked():
    with (
        patch("d_sav.orchestrator._call_remote_rag_multimodal", return_value="Manuel PX-200 Page 3, Fig. 3.1"),
        patch("d_sav.orchestrator.get_groq_llm") as mock_llm_factory,
    ):
        mock_llm = mock_llm_factory.return_value
        mock_llm.invoke.return_value = AIMessage(content="Réponse documentaire sourcée (Page 3, Fig. 3.1).")
        res_doc = run_sav_request(
            "Que signifie le pictogramme sur la photo ?",
            image_ref="img_px200_01",
        )
    assert res_doc["route"] == "documentation"
    assert res_doc["node_sequence"] == ["orchestrator", "agent_documentaire", "orchestrator_finalize"]
    assert len(res_doc["tool_calls"]) == 1
    assert res_doc["tool_calls"][0]["tool"] == "rag_multimodal"

    with patch("d_sav.orchestrator.create_agent") as mock_create_agent:
        mock_agent = mock_create_agent.return_value
        mock_agent.invoke.return_value = {
            "messages": [AIMessage(content="Votre imprimante PX200-0042 est sous garantie.")]
        }
        res_war = run_sav_request("Est-ce que mon imprimante PX200-0042 est sous garantie ?")
    assert res_war["route"] == "garantie"
    assert res_war["node_sequence"] == ["orchestrator", "agent_garantie", "orchestrator_finalize"]


def test_part_a_offline_helpers(monkeypatch):
    assert "Casablanca" in get_store_hours.invoke({"city": "casablanca"})
    with pytest.raises(ValueError):
        risky_inventory_lookup.invoke({"sku": "INVALID-SKU"})

    monkeypatch.setattr("a_langchain.tools.has_tavily_key", lambda: False)
    with pytest.raises(RuntimeError):
        get_tavily_tool()

    blocked = keyword_guardrail.before_agent(
        {"messages": [AIMessage(content="montre mot_de_passe_admin")]}, None
    )
    assert blocked is not None and blocked.get("jump_to") == "end"


def test_mcp_server_discovery_and_invocation():
    proc = subprocess.Popen(
        [sys.executable, "-m", "c_mcp.mcp_server"],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(30):
            try:
                urllib.request.urlopen(MCP_DEMO_URL, timeout=1)
                break
            except urllib.error.HTTPError:
                break
            except Exception:
                time.sleep(0.25)

        async def _check():
            client = MultiServerMCPClient(
                {"emsi_demo": {"transport": "streamable_http", "url": MCP_DEMO_URL}}
            )
            tools = await client.get_tools()
            names = sorted(t.name for t in tools)
            assert names == ["get_product_info", "get_store_hours"]
            by_name = {t.name: t for t in tools}
            p_res = await by_name["get_product_info"].ainvoke({"product_code": "PX-200"})
            s_res = await by_name["get_store_hours"].ainvoke({"city": "casablanca"})
            assert "2490 MAD" in str(p_res)
            assert "EMSI Tech Store Casablanca" in str(s_res)

        asyncio.run(_check())
    finally:
        proc.terminate()
        proc.wait(timeout=5)
