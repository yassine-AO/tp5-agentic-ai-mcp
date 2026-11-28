"""B.1 Standalone LangGraph example: shared state, nodes, normal edges, conditional routing."""

from __future__ import annotations

from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class TicketState(TypedDict):
    question: str
    category: str
    answer: str
    steps: list[str]


def classify_node(state: TicketState) -> dict:
    """Classify the incoming question into 'technique' or 'general'."""
    q = state["question"].lower()
    tech_keywords = ("imprimante", "px-200", "bourrage", "voyant", "encre", "wifi")
    category = "technique" if any(kw in q for kw in tech_keywords) else "general"
    return {"category": category, "steps": state.get("steps", []) + ["classify"]}


def route_category(state: TicketState) -> Literal["tech_node", "general_node"]:
    """Conditional edge routing to either tech_node or general_node."""
    return "tech_node" if state["category"] == "technique" else "general_node"


def tech_node(state: TicketState) -> dict:
    """Handle technical printer requests."""
    return {
        "answer": f"[Support Technique] Demande prise en charge : « {state['question']} ».",
        "steps": state["steps"] + ["tech_node"],
    }


def general_node(state: TicketState) -> dict:
    """Handle general inquiries."""
    return {
        "answer": f"[Accueil Général] Bonjour ! Réponse standard pour : « {state['question']} ».",
        "steps": state["steps"] + ["general_node"],
    }


def finalize_node(state: TicketState) -> dict:
    """Normal edge target before termination."""
    return {"steps": state["steps"] + ["finalize"]}


def build_basic_graph():
    builder = StateGraph(TicketState)
    builder.add_node("classify", classify_node)
    builder.add_node("tech_node", tech_node)
    builder.add_node("general_node", general_node)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", route_category)
    builder.add_edge("tech_node", "finalize")
    builder.add_edge("general_node", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile()


graph = build_basic_graph()


if __name__ == "__main__":
    print("=== B.1 Standalone LangGraph (2 branches) ===")
    for q in [
        "Mon imprimante PX-200 a un bourrage papier.",
        "Quels sont vos horaires d'ouverture ?",
    ]:
        out = graph.invoke({"question": q, "category": "", "answer": "", "steps": []})
        print(f"Question : {q}")
        print(f"  Catégorie : {out['category']} | Parcours : {out['steps']}")
        print(f"  Réponse   : {out['answer']}")
