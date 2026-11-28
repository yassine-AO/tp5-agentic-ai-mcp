# Rapport Technique — TP5 EMSI : Agents IA, LangGraph, MCP & Assistant SAV

## 1. Vue d'ensemble et architecture

Ce projet implémente les quatre parties du TP5 dans un dépôt Python unifié et léger, conçu pour fonctionner sur Windows avec **Groq Cloud** comme fournisseur d'inférence (sans GPU local ni entraînement).

- **Partie A (`a_langchain/`)** : Agents LangChain v1.x avec outil personnalisé (`get_store_hours`), mémoire multi-tours par `thread_id` (`InMemorySaver`), intégration d'outils externes (`DuckDuckGoSearchRun`, `TavilySearch`, `PythonREPLTool` local protégé par approbation HITL), les 5 comportements de middleware (`@wrap_model_call`, `@dynamic_prompt`, `@wrap_tool_call`, garde-fou `@before_agent` + `PIIMiddleware`, `HumanInTheLoopMiddleware` avec approbation et rejet), et Agentic RAG.
- **Partie B (`b_langgraph/`)** : Graphe autonome à routage conditionnel (`basic_graph.py`), graphe Agentic RAG explicite (`rag_graph.py`) avec citations ou réponse d'absence de preuve, configuration `langgraph.json` pour LangGraph Studio, et interface web `streamlit_app.py`.
- **Partie C (`c_mcp/`)** : Serveur MCP Streamable HTTP (`FastMCP` sur `127.0.0.1:8001/mcp`) exposant exactement deux outils en lecture seule (`get_product_info`, `get_store_hours`), client agent LangChain/Groq (`MultiServerMCPClient`), et workflow n8n exporté sans secrets (`n8n_workflow_mcp_groq.json`).
- **Partie D (`d_sav/`)** : Assistant SAV multi-agents pour l'imprimante synthétique **PX-200** combinant routage LangGraph, serveur MCP multimodal (`127.0.0.1:8002/mcp`) et consultation de garantie en lecture seule.

---

## 2. Rôle de Groq Cloud et modèles vérifiés

La liste des modèles disponibles sur l'API Groq (`/openai/v1/models`) a été interrogée avant la configuration :
- **`openai/gpt-oss-20b`** (`GROQ_MODEL_FAST`) : modèle rapide avec *tool calling* natif pour les tâches courantes et le routage.
- **`openai/gpt-oss-120b`** (`GROQ_MODEL_SMART`) : modèle avancé sélectionné dynamiquement par le middleware `@wrap_model_call` lorsque le contexte indique une requête complexe.
- **`qwen/qwen3.8-27b`** (`GROQ_MODEL_VISION`) : modèle multimodal vérifié par requête image réelle sur les pictogrammes PNG (`256x256`) pour décrire visuellement les symboles sans coder le diagnostic en dur.

---

## 3. Fonctionnement de la recherche documentaire (TF-IDF)

Le module `shared/rag.py` indexe `data/px200_manual.json` (manuel synthétique PX-200 de 7 sections/figures) via `TfidfVectorizer(ngram_range=(1, 2), stop_words=french_stops)` et similarité cosinus.
- Chaque enregistrement conserve ses métadonnées : `manual_title`, `page`, `figure` (ex. `Fig. 3.1`), `section`.
- Un seuil minimal (`min_score=0.05`) garantit que les requêtes hors corpus (ex. recette de cuisine) renvoient `AUCUNE_EVIDENCE` afin d'éviter les hallucinations.

---

## 4. Routage SAV et données synthétiques (Partie D)

- **Données synthétiques (`data/`)** : `store_fixtures.json`, `warranty_registry.json` (`PX200-0042` acheté le `2025-11-15` pour `24` mois, `PX200-0010` expiré), `px200_manual.json`, et deux pictogrammes générés par `data/generate_images.py` (`img_px200_01.png` : triangle orange + feuille froissée + LED orange ; `img_px200_02.png` : goutte d'encre bleue + LED bleue).
- **Orchestrateur (`d_sav/orchestrator.py`)** :
  - `orchestrator` classe la requête vers `documentation` ou `garantie`.
  - L'arête conditionnelle active **un seul** spécialiste : `agent_documentaire` (qui appelle `rag_multimodal` via MCP Streamable HTTP) ou `agent_garantie` (qui appelle l'outil local en lecture seule `consulter_garantie`).
  - Après la réponse du spécialiste, `orchestrator_finalize` reprend le contrôle et termine (`END`), sans boucle ni appel à l'autre spécialiste.

### Sorties observées des deux scénarios SAV requis

**Scénario 1 (`documentation` + `img_px200_01`)** :
- Route : `documentation`
- Séquence de nœuds : `['orchestrator', 'agent_documentaire', 'orchestrator_finalize']`
- Appel outil : `[{'tool': 'rag_multimodal', 'transport': 'mcp_streamable_http', 'image_ref': 'img_px200_01'}]`
- Réponse : identifie le pictogramme (triangle orange avec feuille froissée) comme un **bourrage papier**, cite *Manuel Utilisateur Imprimante PX-200* (**Page 3, Fig. 3.1**, **Page 3, Fig. 3.2**, **Page 2, Fig. 2.1**) et détaille la procédure de dégagement.

**Scénario 2 (`garantie` + `PX200-0042`)** :
- Route : `garantie`
- Séquence de nœuds : `['orchestrator', 'agent_garantie', 'orchestrator_finalize']`
- Appel outil : `[{'tool': 'consulter_garantie', 'transport': 'local', 'args': {'serial_number': 'PX200-0042'}}]`
- Réponse : confirme que l'appareil `PX200-0042` (*Atelier Atlas SARL*) est **SOUS GARANTIE (valide)** jusqu'au **15 novembre 2027** (achat le 15 novembre 2025, couverture 24 mois).

**Vérification d'impact visuel (`img_px200_01` vs `img_px200_02`)** :
- Avec `img_px200_01` : top-1 = **Page 3, Fig. 3.1** (score 0.33, bourrage papier).
- Avec `img_px200_02` : top-1 = **Page 4, Fig. 4.1** (score 0.4177, niveau d'encre critique / goutte bleue).

---

## 5. Tableau récapitulatif des tests

| Composant / Test | Type | Statut | Détails observés |
| :--- | :--- | :--- | :--- |
| Suite `pytest` (`tests/test_suite.py`) | Automatisé (hors-ligne + MCP local) | **PASS (7/7)** | Routage, TF-IDF, garantie lecture seule, sensibilité image, MCP discovery/call. |
| Partie A (`a_langchain.demos --demo all`) | Live (Groq + DuckDuckGo) | **PASS** | Basic, mémoire `thread_id`, DuckDuckGo, PythonREPL+HITL, 5 middlewares, Agentic RAG. |
| Partie A — Tavily (`tavily_search`) | Live (`TAVILY_API_KEY`) | **PASS** | Appels `tavily_search` vérifiés avec `GROQ_MODEL_FAST` ; résultats sourcés retournés. |
| Partie B.1 & B.2 (`basic_graph`, `rag_graph`) | Live (Groq) | **PASS** | 2 branches exercées ; réponse sourcée (`Page 5, Fig. 5.1`) et refus hors corpus. |
| Partie B.3 (`langgraph dev` port 2024) | Live (API locale) | **PASS** | Thread créé et exécution complète de `px200_rag` via `/runs/wait`. |
| Partie B.4 (Streamlit `streamlit_app.py`) | Live (`AppTest` + serveur 8501) | **PASS (`AppTest`)** | Réponse + expander `Sources du manuel` vérifiés ; navigateur bloqué (voir ci-dessous). |
| Partie C.1 & C.3 (`mcp_server` + `agent_client`) | Live (Groq + Streamable HTTP) | **PASS** | Découverte et appel distant de `get_product_info` et `get_store_hours`. |
| Partie C.2 (MCP Inspector CLI) | Live (`npx @modelcontextprotocol/inspector --cli`) | **PASS** | `tools/list` et `tools/call` vérifiés sur `get_product_info` et `get_store_hours` (port 8001). |
| Partie C.4 (n8n) | Export JSON prêt | **Non vérifié en live** | `n8n` CLI absent ; workflow `n8n_workflow_mcp_groq.json` fourni sans secrets. |
| Partie D (`d_sav.demo`) | Live (Groq + Vision + MCP 8002) | **PASS** | Scénarios 1 & 2 complets + différence `img_px200_01` vs `img_px200_02` vérifiée. |

---

## 6. Points bloquants ou actions manuelles restantes

1. **LangGraph Studio (navigateur)** : le serveur local `langgraph dev` (port `2024`) a été vérifié via son API HTTP (`/threads`, `/runs/wait` sur `px200_rag`), mais l'interface web Studio (`https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`) n'a pas pu être ouverte par le sous-agent navigateur car le débogage à distance Chrome (`DevToolsActivePort`) n'est pas activé (et Studio peut demander une connexion LangSmith).
2. **n8n (exécution live)** : Docker Desktop n'est pas démarré (`//./pipe/dockerDesktopLinuxEngine` introuvable) et `n8n` n'est pas préinstallé localement. Le workflow importable sans secrets [`c_mcp/n8n_workflow_mcp_groq.json`](c_mcp/n8n_workflow_mcp_groq.json) est prêt ; il reste à démarrer n8n, importer le JSON, lier votre credential Groq API et exécuter un message test avec `c_mcp.mcp_server` actif sur le port `8001`.
