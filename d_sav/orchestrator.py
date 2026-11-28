"""D.1 LangGraph SAV orchestrator routing between `agent_documentaire` and `agent_garantie`."""

from __future__ import annotations

import asyncio
from typing import Literal, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, START, StateGraph

from d_sav.tools import consulter_garantie
from shared.config import GROQ_MODEL_FAST, MCP_SAV_URL, get_groq_llm


class SavState(TypedDict):
    question: str
    image_ref: str
    route: str
    node_sequence: list[str]
    tool_calls: list[dict]
    raw_evidence: str
    final_answer: str


def orchestrator_node(state: SavState) -> dict:
    """Classify request into 'documentation' or 'garantie' and initialize trace."""
    q = state["question"].lower()
    warranty_keywords = ("garantie", "numéro de série", "numero de serie", "px200-", "expir")
    if any(kw in q for kw in warranty_keywords) and not state.get("image_ref"):
        route = "garantie"
    else:
        route = "documentation"
    return {
        "route": route,
        "node_sequence": list(state.get("node_sequence", [])) + ["orchestrator"],
    }


def route_to_specialist(state: SavState) -> Literal["agent_documentaire", "agent_garantie"]:
    """Route to exactly one specialist node."""
    return "agent_garantie" if state["route"] == "garantie" else "agent_documentaire"


async def _call_remote_rag_multimodal(question: str, image_ref: str) -> str:
    client = MultiServerMCPClient(
        {
            "emsi_sav": {
                "transport": "streamable_http",
                "url": MCP_SAV_URL,
            }
        }
    )
    tools = await client.get_tools()
    rag_tool = next((t for t in tools if t.name == "rag_multimodal"), None)
    if rag_tool is None:
        raise RuntimeError("Outil MCP 'rag_multimodal' introuvable sur le serveur SAV.")
    result = await rag_tool.ainvoke({"question": question, "image_ref": image_ref})
    if isinstance(result, list):
        return "\n".join(
            part.get("text", str(part)) if isinstance(part, dict) else str(part)
            for part in result
        )
    return str(result)


def agent_documentaire_node(state: SavState) -> dict:
    """Specialist node calling remote `rag_multimodal` via MCP Streamable HTTP + Groq synthesis."""
    question = state["question"]
    image_ref = state.get("image_ref", "")

    evidence = asyncio.run(_call_remote_rag_multimodal(question, image_ref))
    tool_trace = list(state.get("tool_calls", [])) + [
        {"tool": "rag_multimodal", "transport": "mcp_streamable_http", "image_ref": image_ref}
    ]

    llm = get_groq_llm(GROQ_MODEL_FAST)
    sys_msg = SystemMessage(
        content=(
            "Tu es l'agent documentaire SAV de l'imprimante PX-200.\n"
            "Réponds en français uniquement à partir des preuves fournies ci-dessous.\n"
            "- Cite explicitement le titre du manuel, la page et la figure (ex: Page 3, Fig. 3.1).\n"
            "- Si les preuves indiquent IMAGE_INTROUVABLE ou AUCUNE_EVIDENCE, dis-le clairement sans inventer."
        )
    )
    user_msg = HumanMessage(
        content=f"Question client : {question}\n\nPreuves récupérées via MCP rag_multimodal :\n{evidence}"
    )
    ai_resp = llm.invoke([sys_msg, user_msg])

    return {
        "node_sequence": state["node_sequence"] + ["agent_documentaire"],
        "tool_calls": tool_trace,
        "raw_evidence": evidence,
        "final_answer": str(ai_resp.content),
    }


def agent_garantie_node(state: SavState) -> dict:
    """Specialist node using local `consulter_garantie` tool + Groq synthesis."""
    agent = create_agent(
        model=get_groq_llm(GROQ_MODEL_FAST),
        tools=[consulter_garantie],
        system_prompt=(
            "Tu es l'agent garantie SAV. Appelle obligatoirement l'outil `consulter_garantie` "
            "avec le numéro de série mentionné par le client, puis réponds clairement en français."
        ),
    )
    res = agent.invoke({"messages": [("user", state["question"])]})

    tool_trace = list(state.get("tool_calls", []))
    raw_evidence = ""
    for m in res.get("messages", []):
        if getattr(m, "type", None) == "ai" and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                tool_trace.append({"tool": tc["name"], "transport": "local", "args": tc["args"]})
        elif getattr(m, "type", None) == "tool":
            raw_evidence = str(m.content)

    final_text = ""
    for m in reversed(res.get("messages", [])):
        if getattr(m, "type", None) == "ai" and getattr(m, "content", ""):
            final_text = str(m.content)
            break

    return {
        "node_sequence": state["node_sequence"] + ["agent_garantie"],
        "tool_calls": tool_trace,
        "raw_evidence": raw_evidence,
        "final_answer": final_text,
    }


def orchestrator_finalize_node(state: SavState) -> dict:
    """Return control to orchestrator and terminate cleanly."""
    return {
        "node_sequence": state["node_sequence"] + ["orchestrator_finalize"],
    }


def build_sav_graph():
    builder = StateGraph(SavState)
    builder.add_node("orchestrator", orchestrator_node)
    builder.add_node("agent_documentaire", agent_documentaire_node)
    builder.add_node("agent_garantie", agent_garantie_node)
    builder.add_node("orchestrator_finalize", orchestrator_finalize_node)

    builder.add_edge(START, "orchestrator")
    builder.add_conditional_edges("orchestrator", route_to_specialist)
    builder.add_edge("agent_documentaire", "orchestrator_finalize")
    builder.add_edge("agent_garantie", "orchestrator_finalize")
    builder.add_edge("orchestrator_finalize", END)
    return builder.compile()


sav_graph = build_sav_graph()


def run_sav_request(question: str, image_ref: str = "") -> SavState:
    """Execute one SAV request through the orchestrator graph."""
    return sav_graph.invoke(
        {
            "question": question,
            "image_ref": image_ref,
            "route": "",
            "node_sequence": [],
            "tool_calls": [],
            "raw_evidence": "",
            "final_answer": "",
        }
    )
