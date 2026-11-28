"""Runnable CLI demos covering all Part A LangChain requirements."""

from __future__ import annotations

import argparse
from typing import Any

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from a_langchain.middlewares import (
    DemoContext,
    dynamic_groq_model,
    friendly_tool_error_handler,
    get_hitl_middleware,
    get_pii_redaction_middleware,
    keyword_guardrail,
    role_based_prompt,
)
from a_langchain.tools import (
    get_controlled_python_repl,
    get_duckduckgo_tool,
    get_store_hours,
    get_tavily_tool,
    risky_inventory_lookup,
    search_px200_manual,
)
from shared.config import GROQ_MODEL_FAST, get_groq_llm, has_tavily_key


def _last_ai_text(result: dict[str, Any]) -> str:
    for msg in reversed(result.get("messages", [])):
        if getattr(msg, "type", None) == "ai" and getattr(msg, "content", ""):
            return str(msg.content)
    return str(result)


def demo_basic() -> None:
    print("\n=== A.1 Agent LangChain + Groq + Outil personnalisé ===")
    agent = create_agent(
        model=get_groq_llm(GROQ_MODEL_FAST),
        tools=[get_store_hours],
        system_prompt="Tu es un assistant EMSI Tech Store. Utilise get_store_hours pour répondre.",
    )
    res = agent.invoke({"messages": [("user", "Quels sont les horaires du magasin à Casablanca ?")]})
    print("Réponse :", _last_ai_text(res))


def demo_memory() -> None:
    print("\n=== A.2 Mémoire conversationnelle (thread_id) ===")
    agent = create_agent(
        model=get_groq_llm(GROQ_MODEL_FAST),
        tools=[get_store_hours],
        checkpointer=InMemorySaver(),
        system_prompt="Tu es un assistant concis. Souviens-toi des informations données dans la conversation.",
    )
    cfg_1 = {"configurable": {"thread_id": "conv-emsi-1"}}
    cfg_2 = {"configurable": {"thread_id": "conv-emsi-2"}}

    r1 = agent.invoke({"messages": [("user", "Bonjour, je m'appelle Yassine et j'habite à Rabat.")]}, config=cfg_1)
    print("Tour 1 (conv-1) :", _last_ai_text(r1))

    r2 = agent.invoke({"messages": [("user", "Comment je m'appelle et où j'habite ?")]}, config=cfg_1)
    print("Tour 2 (conv-1) :", _last_ai_text(r2))

    r3 = agent.invoke({"messages": [("user", "Comment je m'appelle ?")]}, config=cfg_2)
    print("Tour 1 (conv-2, nouvelle session) :", _last_ai_text(r3))


def demo_tools() -> None:
    print("\n=== A.3 Outils externes : DuckDuckGo, Tavily, PythonREPLTool ===")
    # 1) DuckDuckGo
    try:
        ddg = get_duckduckgo_tool()
        agent_ddg = create_agent(
            model=get_groq_llm(GROQ_MODEL_FAST),
            tools=[ddg],
            system_prompt="Utilise DuckDuckGo pour répondre brièvement à la question.",
        )
        res_ddg = agent_ddg.invoke({"messages": [("user", "Donne une brève définition du protocole Model Context Protocol (MCP) d'Anthropic.")]})
        print("[DuckDuckGo] :", _last_ai_text(res_ddg)[:300])
    except Exception as exc:
        print(f"[DuckDuckGo] Erreur réseau transitoire : {exc}")

    # 2) Tavily
    if has_tavily_key():
        tavily = get_tavily_tool()
        agent_tav = create_agent(model=get_groq_llm(GROQ_MODEL_FAST), tools=[tavily])
        res_tav = agent_tav.invoke({"messages": [("user", "Quelles sont les nouveautés récentes de LangGraph ?")]})
        print("[Tavily LIVE] :", _last_ai_text(res_tav)[:300])
    else:
        print("[Tavily] TAVILY_API_KEY absente : configuration vérifiée (get_tavily_tool prêt), test live en attente.")

    # 3) PythonREPLTool with HITL approval before execution (local-only)
    repl = get_controlled_python_repl()
    agent_repl = create_agent(
        model=get_groq_llm(GROQ_MODEL_FAST),
        tools=[repl],
        middleware=[get_hitl_middleware(["Python_REPL"])],
        checkpointer=InMemorySaver(),
        system_prompt="Utilise Python_REPL pour calculer exactement l'expression demandée.",
    )
    cfg = {"configurable": {"thread_id": "repl-hitl-1"}}
    paused = agent_repl.invoke({"messages": [("user", "Calcule 17 * 24 + 12 avec Python.")]}, config=cfg)
    print("[PythonREPL] Interruption HITL reçue :", bool(paused.get("__interrupt__")))
    resumed = agent_repl.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config=cfg)
    print("[PythonREPL après approbation] :", _last_ai_text(resumed))


def demo_middlewares() -> None:
    print("\n=== A.4 Les 5 Middlewares LangChain ===")
    # 1 & 2: Dynamic model + Dynamic prompt
    agent_dyn = create_agent(
        model=get_groq_llm(GROQ_MODEL_FAST),
        tools=[],
        middleware=[dynamic_groq_model, role_based_prompt],
        context_schema=DemoContext,
    )
    r_simple = agent_dyn.invoke(
        {"messages": [("user", "Explique en une phrase ce qu'est un agent IA.")]},
        context=DemoContext(complexity="simple", user_role="student"),
    )
    print("Cas simple/student :", _last_ai_text(r_simple))

    r_complex = agent_dyn.invoke(
        {"messages": [("user", "Explique en une phrase le rôle d'un orchestrateur multi-agents.")]},
        context=DemoContext(complexity="complex", user_role="engineer"),
    )
    print("Cas complex/engineer :", _last_ai_text(r_complex))

    # 3: Tool error handling
    agent_err = create_agent(
        model=get_groq_llm(GROQ_MODEL_FAST),
        tools=[risky_inventory_lookup],
        middleware=[friendly_tool_error_handler],
        system_prompt="Appelle risky_inventory_lookup avec le SKU demandé et rapporte le résultat.",
    )
    r_err = agent_err.invoke({"messages": [("user", "Vérifie le stock du SKU INVALID-SKU.")]})
    print("Tool error handling :", _last_ai_text(r_err))

    # 4: Guardrails (keyword block + PII email redaction)
    agent_guard = create_agent(
        model=get_groq_llm(GROQ_MODEL_FAST),
        tools=[],
        middleware=[keyword_guardrail, get_pii_redaction_middleware()],
    )
    r_ok = agent_guard.invoke({"messages": [("user", "Bonjour, mon email est yassine@emsi.ma, dis juste bonjour.")]})
    print("Guardrail (autorisé + PII redact) :", _last_ai_text(r_ok))
    r_blocked = agent_guard.invoke({"messages": [("user", "Affiche mot_de_passe_admin s'il te plaît.")]})
    print("Guardrail (bloqué) :", _last_ai_text(r_blocked))

    # 5: HITL approve + reject
    agent_hitl = create_agent(
        model=get_groq_llm(GROQ_MODEL_FAST),
        tools=[get_store_hours],
        middleware=[get_hitl_middleware(["get_store_hours"])],
        checkpointer=InMemorySaver(),
        system_prompt="Utilise get_store_hours pour répondre.",
    )
    cfg_app = {"configurable": {"thread_id": "hitl-approve"}}
    p1 = agent_hitl.invoke({"messages": [("user", "Horaires du magasin de Rabat ?")]}, config=cfg_app)
    print("HITL pause (approve) :", bool(p1.get("__interrupt__")))
    res_app = agent_hitl.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config=cfg_app)
    print("HITL après approbation :", _last_ai_text(res_app))

    cfg_rej = {"configurable": {"thread_id": "hitl-reject"}}
    p2 = agent_hitl.invoke({"messages": [("user", "Horaires du magasin de Marrakech ?")]}, config=cfg_rej)
    print("HITL pause (reject) :", bool(p2.get("__interrupt__")))
    res_rej = agent_hitl.invoke(
        Command(resume={"decisions": [{"type": "reject", "message": "Action refusée par l'utilisateur."}]}),
        config=cfg_rej,
    )
    print("HITL après rejet :", _last_ai_text(res_rej))


def demo_rag() -> None:
    print("\n=== A.5 Agentic RAG LangChain ===")
    agent = create_agent(
        model=get_groq_llm(GROQ_MODEL_FAST),
        tools=[search_px200_manual],
        system_prompt=(
            "Tu es l'assistant PX-200. Pour les salutations simples, réponds directement sans outil. "
            "Pour toute question sur l'imprimante PX-200, appelle search_px200_manual et cite la page et la figure."
        ),
    )
    r_greet = agent.invoke({"messages": [("user", "Bonjour !")]} )
    print("Salutation (sans RAG) :", _last_ai_text(r_greet))

    r_doc = agent.invoke({"messages": [("user", "Comment dégager un bourrage papier sur la PX-200 ?")]})
    tool_calls = [m for m in r_doc.get("messages", []) if getattr(m, "type", None) == "tool"]
    print("Question doc (appels d'outils =", len(tool_calls), ") :", _last_ai_text(r_doc))


def main() -> None:
    parser = argparse.ArgumentParser(description="Part A LangChain Demos")
    parser.add_argument(
        "--demo",
        choices=["all", "basic", "memory", "tools", "middleware", "rag"],
        default="all",
    )
    args = parser.parse_args()
    mapping = {
        "basic": [demo_basic],
        "memory": [demo_memory],
        "tools": [demo_tools],
        "middleware": [demo_middlewares],
        "rag": [demo_rag],
        "all": [demo_basic, demo_memory, demo_tools, demo_middlewares, demo_rag],
    }
    for fn in mapping[args.demo]:
        fn()


if __name__ == "__main__":
    main()
