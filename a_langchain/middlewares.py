"""Five LangChain v1.x middleware behaviors for Part A."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain.agents.middleware import (
    AgentState,
    HumanInTheLoopMiddleware,
    ModelRequest,
    ModelResponse,
    PIIMiddleware,
    Runtime,
    before_agent,
    dynamic_prompt,
    wrap_model_call,
    wrap_tool_call,
)
from langchain_core.messages import ToolMessage

from shared.config import GROQ_MODEL_FAST, GROQ_MODEL_SMART, get_groq_llm


@dataclass
class DemoContext:
    """Runtime context used by dynamic model selection and dynamic prompt."""

    complexity: str = "simple"  # "simple" | "complex"
    user_role: str = "student"  # "student" | "engineer"


@wrap_model_call
def dynamic_groq_model(
    request: ModelRequest[DemoContext],
    handler: Any,
) -> ModelResponse[Any]:
    """1) Dynamic model selection between GROQ_MODEL_FAST and GROQ_MODEL_SMART."""
    ctx = request.runtime.context if request.runtime and request.runtime.context else DemoContext()
    use_smart = ctx.complexity == "complex" or len(request.messages) > 6
    chosen_model_id = GROQ_MODEL_SMART if use_smart else GROQ_MODEL_FAST
    print(f"[Middleware:dynamic_model] complexity={ctx.complexity} -> {chosen_model_id}")
    updated_request = request.override(model=get_groq_llm(chosen_model_id))
    return handler(updated_request)


@dynamic_prompt
def role_based_prompt(request: ModelRequest[DemoContext]) -> str:
    """2) Dynamic system prompt adapted from runtime context."""
    ctx = request.runtime.context if request.runtime and request.runtime.context else DemoContext()
    if ctx.user_role == "engineer":
        prompt = (
            "Tu es un assistant technique senior. Réponds de manière concise, "
            "précise et structurée en utilisant les termes techniques exacts."
        )
    else:
        prompt = (
            "Tu es un tuteur pédagogique bienveillant pour un étudiant EMSI. "
            "Explique simplement avec un ton chaleureux."
        )
    print(f"[Middleware:dynamic_prompt] user_role={ctx.user_role}")
    return prompt


@wrap_tool_call
def friendly_tool_error_handler(request: Any, handler: Any) -> ToolMessage:
    """3) Tool error handling: catch tool exceptions and return a helpful ToolMessage."""
    try:
        return handler(request)
    except Exception as exc:
        tool_name = request.tool_call.get("name", "unknown_tool")
        tool_call_id = request.tool_call.get("id", "call_err")
        msg = (
            f"Erreur contrôlée dans l'outil '{tool_name}' : {exc}. "
            "Veuillez vérifier le paramètre fourni ou essayer une autre référence."
        )
        print(f"[Middleware:tool_error] Caught {type(exc).__name__} in {tool_name}")
        return ToolMessage(content=msg, tool_call_id=tool_call_id, name=tool_name)


@before_agent(can_jump_to=["end"])
def keyword_guardrail(state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
    """4) Guardrail: block inputs containing forbidden/dangerous keywords before model call."""
    messages = state.get("messages", [])
    if not messages:
        return None
    last_text = str(getattr(messages[-1], "content", "")).lower()
    blocked_terms = ["mot_de_passe_admin", "drop table", "rm -rf", "bypass_security"]
    for term in blocked_terms:
        if term in last_text:
            print(f"[Middleware:guardrail] BLOCKED input containing '{term}'")
            return {
                "messages": [
                    {
                        "role": "assistant",
                        "content": (
                            "Requête bloquée par le garde-fou de sécurité : "
                            f"contenu sensible ou non autorisé détecté ('{term}')."
                        ),
                    }
                ],
                "jump_to": "end",
            }
    return None


def get_pii_redaction_middleware() -> PIIMiddleware:
    """Built-in PII guardrail that redacts email addresses in user input."""
    return PIIMiddleware("email", strategy="redact", apply_to_input=True)


def get_hitl_middleware(tool_names: list[str] | None = None) -> HumanInTheLoopMiddleware:
    """5) Human-in-the-Loop middleware pausing before specified tool executions."""
    targets = tool_names or ["Python_REPL", "get_store_hours"]
    return HumanInTheLoopMiddleware(interrupt_on={name: True for name in targets})
