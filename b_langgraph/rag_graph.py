"""B.2 Explicit LangGraph Agentic RAG chatbot reusing shared TF-IDF retrieval."""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from shared.config import GROQ_MODEL_FAST, get_groq_llm
from shared.rag import get_retriever


class RagState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    sources: list[str]


@tool
def search_px200_docs(query: str) -> str:
    """Search the PX-200 printer manual for technical procedures, LEDs, and figures."""
    retriever = get_retriever()
    results = retriever.search(query, top_k=3, min_score=0.05)
    return retriever.format_results(results)


SYSTEM_PROMPT = (
    "Tu es un assistant Agentic RAG pour l'imprimante PX-200.\n"
    "- Pour une salutation simple, réponds directement sans appeler d'outil.\n"
    "- Pour toute question factuelle ou technique, appelle l'outil `search_px200_docs`.\n"
    "- Si l'outil renvoie `AUCUNE_EVIDENCE`, dis clairement que le manuel PX-200 ne "
    "contient pas d'information à ce sujet et n'invente rien.\n"
    "- Sinon, réponds en français en citant le titre du manuel, la page et la figure."
)


def agent_node(state: RagState) -> dict:
    """Call Groq with the search_px200_docs tool bound."""
    llm = get_groq_llm(GROQ_MODEL_FAST).bind_tools([search_px200_docs])
    msgs = [SystemMessage(content=SYSTEM_PROMPT)] + list(state["messages"])
    response = llm.invoke(msgs)
    return {"messages": [response]}


def should_retrieve(state: RagState) -> Literal["retrieve", "__end__"]:
    """Route to 'retrieve' if the LLM issued a tool call, otherwise terminate."""
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "retrieve"
    return "__end__"


def retrieve_node(state: RagState) -> dict:
    """Execute search_px200_docs tool calls and collect source citations."""
    last = state["messages"][-1]
    tool_messages: list[ToolMessage] = []
    sources: list[str] = list(state.get("sources", []))

    for tc in getattr(last, "tool_calls", []):
        query = tc.get("args", {}).get("query", "")
        retriever = get_retriever()
        hits = retriever.search(query, top_k=3, min_score=0.05)
        formatted = retriever.format_results(hits)
        for h in hits:
            cite = f"{h['manual_title']} — Page {h['page']}, {h['figure']} ({h['section']})"
            if cite not in sources:
                sources.append(cite)
        tool_messages.append(
            ToolMessage(content=formatted, tool_call_id=tc["id"], name=tc["name"])
        )
    return {"messages": tool_messages, "sources": sources}


def build_rag_graph():
    builder = StateGraph(RagState)
    builder.add_node("agent", agent_node)
    builder.add_node("retrieve", retrieve_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent", should_retrieve, {"retrieve": "retrieve", "__end__": END}
    )
    builder.add_edge("retrieve", "agent")
    return builder.compile()


graph = build_rag_graph()


def run_rag_turn(user_text: str, history: list[AnyMessage] | None = None) -> dict:
    """Run one turn of the Agentic RAG graph and return reply + sources."""
    msgs = list(history or []) + [("user", user_text)]
    out = graph.invoke({"messages": msgs, "sources": []})
    reply = ""
    for m in reversed(out["messages"]):
        if isinstance(m, AIMessage) and m.content:
            reply = str(m.content)
            break
    return {
        "reply": reply,
        "sources": out.get("sources", []),
        "messages": out["messages"],
    }


if __name__ == "__main__":
    print("=== B.2 LangGraph Agentic RAG ===")
    for q in [
        "Comment nettoyer les têtes d'impression de la PX-200 ?",
        "Quelle est la recette de la tarte aux pommes ?",
    ]:
        res = run_rag_turn(q)
        print(f"\nQuestion : {q}")
        print(f"Réponse  : {res['reply']}")
        print(f"Sources  : {res['sources']}")
