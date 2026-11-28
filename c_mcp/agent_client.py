"""C.3 LangChain/LangGraph agent connecting to the MCP server over Streamable HTTP."""

from __future__ import annotations

import asyncio

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

from shared.config import GROQ_MODEL_FAST, MCP_DEMO_URL, get_groq_llm


async def run_mcp_agent_demo(
    question: str = "Quelles sont les infos sur le produit PX-200 et les horaires du magasin de Rabat ?",
) -> dict:
    client = MultiServerMCPClient(
        {
            "emsi_demo": {
                "transport": "streamable_http",
                "url": MCP_DEMO_URL,
            }
        }
    )
    tools = await client.get_tools()
    tool_names = [t.name for t in tools]
    print("Outils MCP découverts :", tool_names)

    agent = create_agent(
        model=get_groq_llm(GROQ_MODEL_FAST),
        tools=tools,
        system_prompt=(
            "Tu es un assistant EMSI Tech Store. Utilise les outils MCP distants "
            "`get_product_info` et `get_store_hours` pour répondre avec précision."
        ),
    )
    result = await agent.ainvoke({"messages": [("user", question)]})

    tool_calls_trace = []
    for msg in result.get("messages", []):
        if getattr(msg, "type", None) == "ai" and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                tool_calls_trace.append({"name": tc["name"], "args": tc["args"]})
        elif getattr(msg, "type", None) == "tool":
            print(f"[MCP Tool Result: {msg.name}] {msg.content}")

    reply = ""
    for msg in reversed(result.get("messages", [])):
        if getattr(msg, "type", None) == "ai" and getattr(msg, "content", ""):
            reply = str(msg.content)
            break

    print("Trace appels MCP :", tool_calls_trace)
    print("Réponse finale :", reply)
    return {"tools": tool_names, "tool_calls": tool_calls_trace, "reply": reply}


if __name__ == "__main__":
    asyncio.run(run_mcp_agent_demo())
