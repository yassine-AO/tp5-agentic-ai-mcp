# TP5 EMSI — Agents IA, LangGraph, MCP & Assistant SAV Multimodal

Projet Python léger et modulaire utilisant **Groq Cloud** (sans GPU local ni entraînement), **LangChain**, **LangGraph**, **Streamable HTTP MCP**, **Streamlit** et **n8n**.

---

## 1. Structure du projet

```text
tp5-agentic-ai-mcp/
├── a_langchain/          # Partie A : Agents LangChain, mémoire, outils, 5 middlewares, Agentic RAG
├── b_langgraph/          # Partie B : Graphes LangGraph, langgraph.json (Studio) & interface Streamlit
├── c_mcp/                # Partie C : Serveur MCP Streamable HTTP (port 8001), client Groq & workflow n8n
├── d_sav/                # Partie D : Assistant SAV imprimante PX-200 (orchestrateur + MCP multimodal 8002)
├── shared/               # Configuration Groq/env et indexation TF-IDF légère
├── data/                 # Fixtures synthétiques (manuel PX-200, registre garantie, magasins, images PNG)
├── tests/                # Suite de tests automatisés hors-ligne (pytest)
├── langgraph.json        # Configuration pour LangGraph Studio / langgraph dev
├── requirements.txt      # Dépendances Python
├── .env.example          # Modèle de configuration (sans secrets)
├── README.md             # Ce guide d'utilisation (PowerShell)
└── RAPPORT.md            # Rapport complet pour le professeur
```

### Choix de l'indexation documentaire (TF-IDF)
La recherche documentaire (`shared/rag.py`) utilise un index **TF-IDF** (`scikit-learn`, `ngram_range=(1, 2)`, avec liste de mots vides français) sur les passages et légendes de figures de `data/px200_manual.json` en conservant les métadonnées (`manual_title`, `page`, `figure`, `section`).  
Ce choix évite tout serveur de base vectorielle ou modèle d'embeddings lourd sur un PC à RAM limitée sans GPU.

---

## 2. Installation et configuration (Windows PowerShell)

```powershell
# 1. Créer et activer l'environnement virtuel (avec uv ou python -m venv)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Installer les dépendances
python -m pip install -r requirements.txt

# 3. Configurer les variables d'environnement
Copy-Item .env.example .env
# Éditer .env et renseigner GROQ_API_KEY (et optionnellement TAVILY_API_KEY)
```

### Modèles Groq configurés (`.env`)
- `GROQ_MODEL_FAST=openai/gpt-oss-20b` (tool calling rapide)
- `GROQ_MODEL_SMART=openai/gpt-oss-120b` (modèle avancé pour la sélection dynamique)
- `GROQ_MODEL_VISION=qwen/qwen3.8-27b` (analyse visuelle des pictogrammes)

---

## 3. Commandes d'exécution par partie

### Tests automatisés hors-ligne
```powershell
.\.venv\Scripts\pytest.exe -v
```

### Partie A — LangChain
```powershell
# Tout exécuter en une commande
.\.venv\Scripts\python.exe -m a_langchain.demos --demo all

# Ou cibler une sous-partie : basic | memory | tools | middleware | rag
.\.venv\Scripts\python.exe -m a_langchain.demos --demo middleware
```
Exemples de prompts testés :
- *« Quels sont les horaires du magasin à Casablanca ? »*
- *« Comment dégager un bourrage papier sur la PX-200 ? »*

### Partie B — LangGraph, Studio & Streamlit
```powershell
# B.1 Graphe autonome (2 branches conditionnelles)
.\.venv\Scripts\python.exe -m b_langgraph.basic_graph

# B.2 Graphe Agentic RAG (question documentée + question hors corpus)
.\.venv\Scripts\python.exe -m b_langgraph.rag_graph

# B.3 Serveur local LangGraph Studio (http://127.0.0.1:2024)
.\.venv\Scripts\langgraph.exe dev --no-browser --port 2024

# B.4 Interface chat Streamlit (http://localhost:8501)
.\.venv\Scripts\streamlit.exe run b_langgraph\streamlit_app.py --server.port 8501
```

### Partie C — MCP (Serveur, Inspector, Client Groq, n8n)
```powershell
# Terminal 1 : Démarrer le serveur MCP Streamable HTTP (http://127.0.0.1:8001/mcp)
.\.venv\Scripts\python.exe -m c_mcp.mcp_server

# Terminal 2 : Lancer MCP Inspector (interface web locale)
npx @modelcontextprotocol/inspector
# Dans Inspector : Transport = Streamable HTTP, URL = http://127.0.0.1:8001/mcp

# Terminal 2 : Tester l'agent LangChain/Groq connecté en MCP Streamable HTTP
.\.venv\Scripts\python.exe -m c_mcp.agent_client
```

#### Importer le workflow dans n8n
1. Démarrer le serveur MCP (`.\.venv\Scripts\python.exe -m c_mcp.mcp_server`).
2. Dans n8n (local ou Docker), importer le fichier `c_mcp/n8n_workflow_mcp_groq.json`.
3. Ouvrir le nœud **Groq Chat Model** et sélectionner votre credential Groq API (aucun secret n'est stocké dans le JSON).
4. Dans le nœud **MCP Client Tool**, vérifier l'URL :
   - Si n8n tourne dans Docker sur Windows : `http://host.docker.internal:8001/mcp` (déjà configuré).
   - Si n8n tourne directement sur Windows (`npx n8n`) : remplacer par `http://127.0.0.1:8001/mcp`.
5. Ouvrir le chat n8n et envoyer : *« Donne-moi les informations sur le produit PX-200 et les horaires du magasin de Rabat. »*

### Partie D — Assistant SAV Imprimante PX-200
```powershell
# Démo complète autonome (démarre le serveur MCP SAV sur le port 8002 automatiquement)
.\.venv\Scripts\python.exe -m d_sav.demo
```
Scénarios exécutés :
1. **Documentation multimodale (`img_px200_01`)** : *« Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ? »*
2. **Garantie (`PX200-0042`)** : *« Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042. »*
3. **Vérification d'impact visuel** : même question posée avec `img_px200_01` (bourrage papier → `Fig. 3.1`) vs `img_px200_02` (goutte d'encre → `Fig. 4.1`).
