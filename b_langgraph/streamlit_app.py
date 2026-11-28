"""B.4 Minimal Streamlit Chat UI for the LangGraph Agentic RAG chatbot."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is on sys.path when launched via `streamlit run`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from b_langgraph.rag_graph import run_rag_turn  # noqa: E402
from shared.config import GROQ_MODEL_FAST, has_groq_key  # noqa: E402

st.set_page_config(page_title="EMSI PX-200 Agentic RAG", page_icon="🖨️")
st.title("🖨️ Assistant PX-200 — LangGraph Agentic RAG")
st.caption(f"Modèle Groq : `{GROQ_MODEL_FAST}` | Index : TF-IDF sur le manuel synthétique PX-200")

if not has_groq_key():
    st.error("GROQ_API_KEY manquante. Configurez-la dans `.env` avant d'utiliser le chat.")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "lc_messages" not in st.session_state:
    st.session_state.lc_messages = []

for item in st.session_state.chat_history:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])
        if item.get("sources"):
            with st.expander("Sources du manuel"):
                for src in item["sources"]:
                    st.markdown(f"- {src}")

prompt = st.chat_input("Posez une question sur l'imprimante PX-200...")
if prompt:
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Recherche et génération en cours..."):
                result = run_rag_turn(prompt, history=st.session_state.lc_messages)
            reply = result["reply"]
            sources = result["sources"]
            st.session_state.lc_messages = result["messages"]
            st.session_state.chat_history.append(
                {"role": "assistant", "content": reply, "sources": sources}
            )
            st.markdown(reply)
            if sources:
                with st.expander("Sources du manuel", expanded=True):
                    for src in sources:
                        st.markdown(f"- {src}")
        except Exception as exc:
            err_msg = f"Erreur lors de l'exécution du graphe : {exc}"
            st.error(err_msg)
            st.session_state.chat_history.append(
                {"role": "assistant", "content": err_msg, "sources": []}
            )
