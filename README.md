<div align="center">

# MaintiDoc

### Assistant documentaire et agentique pour la maintenance SAN

Retrouver la bonne page du manuel, comprendre la preuve, consulter l'historique
et préparer un ticket sans perdre le contrôle humain.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)
![LangGraph](https://img.shields.io/badge/LangGraph-Agent-FF6B35)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Search-DC244C)
![MCP](https://img.shields.io/badge/MCP-Official%20Server-5B5BD6)
![Streamlit](https://img.shields.io/badge/Streamlit-Interface-FF4B4B?logo=streamlit&logoColor=white)
![Telegram](https://img.shields.io/badge/Telegram-Bot-26A5E4?logo=telegram&logoColor=white)

**[Architecture interactive](https://zairi-yassine.github.io/MaintiDoc/architecture-archify.html)** ·
**[Résultats vérifiés](#résultats-vérifiés)** ·
**[Lancer le projet](#lancer-la-démo-streamlit)** ·
**[Limites](#sécurité-et-limites)**

</div>

---

## Le problème

Un technicien SAN ne cherche pas seulement une réponse. Il doit savoir **d'où vient l'information**, vérifier la page du manuel et décider si une action est nécessaire.

MaintiDoc sépare donc trois responsabilités :

1. **Chercher** dans le texte et les schémas du manuel.
2. **Montrer les preuves** avant de générer une réponse.
3. **Agir seulement après approbation humaine** lorsqu'un ticket doit être créé.

Le projet ne pilote pas le matériel et ne remplace pas le diagnostic d'un technicien qualifié.

## Parcours utilisateur

```text
Question du technicien
        │
        ├── Onglet RAG documentaire
        │   └── pages trouvées → preuves → réponse Qwen citée
        │
        └── Onglet Agent maintenance / Telegram
            └── manuel + historique + tickets ouverts
                └── proposition de ticket
                    └── Approuver ou Refuser
```

## Ce que le projet démontre

| Capacité | Implémentation |
|---|---|
| RAG multimodal | LangChain, BGE-M3 pour le texte, CLIP pour les images |
| Recherche vectorielle | Qdrant, collections texte et images séparées |
| Classement | Fusion RRF par page, puis reranker cross-encoder |
| Génération citée | Qwen2.5-VL via Ollama, sortie Pydantic, contrôle des citations |
| Orchestration | LangGraph pour la recherche, la génération et l'agent |
| Agent outillé | Mistral, `bind_tools`, `tools_condition`, `ToolNode` |
| Intégration externe | Serveur MCP officiel avec `MCPServer`, sans FastMCP |
| Sécurité d'action | Interrupt LangGraph, approbation humaine, jeton lié au contenu |
| Interfaces | Streamlit et bot Telegram connectés au même service agent |

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/architecture-light.svg">
  <img alt="Architecture MaintiDoc" src="docs/architecture-light.svg" width="100%">
</picture>

Version interactive : [ouvrir le diagramme Archify](https://zairi-yassine.github.io/MaintiDoc/architecture-archify.html).

```text
Technicien
├── Streamlit — RAG documentaire
│   ├── recherche texte BGE-M3
│   ├── recherche image CLIP
│   ├── fusion RRF par page
│   ├── reranker cross-encoder
│   ├── preuves citées
│   └── génération Qwen2.5-VL structurée avec Pydantic
│
├── Streamlit — Agent maintenance
└── Telegram — question et boutons Approuver / Refuser
    └── Agent LangGraph avec Mistral
        ├── @tool search_maintidoc
        ├── get_equipment_history via MCP
        ├── get_open_tickets via MCP
        └── create_ticket via MCP, après approbation humaine
```

La chaîne RAG suit ce parcours :

```text
PDF
→ Document LangChain
→ RecursiveCharacterTextSplitter
→ BGE-M3 pour le texte, CLIP pour les images
→ QdrantVectorStore
→ retrievers texte et image
→ fusion RRF par page
→ reranker cross-encoder
→ preuves avec identifiants et pages
→ ChatPromptTemplate + ChatOllama Qwen2.5-VL
→ réponse Pydantic et contrôle des citations
```

LangGraph organise la recherche et la génération dans `src/maintidoc/graph.py`. Dans l'onglet **RAG documentaire**, je montre d'abord les pages trouvées, puis je génère la réponse avec Qwen. Comme ça, on voit les preuves avant de lire la réponse du modèle.

L'agent se trouve dans `src/maintidoc/agent.py`. Il appelle le RAG comme outil avec `@tool search_maintidoc`. Pour l'historique et les tickets, il passe par un serveur MCP officiel construit avec `MCPServer`, pas FastMCP. Le client utilise `ClientSession` et `streamable_http_client`.

Les outils MCP sont :

- `get_equipment_history`
- `get_open_tickets`
- `create_ticket`

Les données MCP sont simulées et marquées `simulated: true`. Un ticket n'est créé qu'après approbation humaine. Le jeton d'approbation est lié au contenu exact du ticket. Si le contenu change, le jeton n'est plus valable. Si la même création approuvée est répétée, le serveur retourne le même ticket au lieu d'en créer un deuxième.

## Résultats vérifiés

Voyant orange :

```text
Question : Que signifie le voyant orange sur le SAN-LAB 2000 ?
Recherche visuelle : orange warning LED storage array front panel
Pages obtenues : 5, 2, 7
```

MPIO :

```text
Question : Que veut dire MPIO dans l'architecture SAN ?
Recherche visuelle : SAN architecture MPID diagram
Pages obtenues : 9, 3, 1
```

La recherche visuelle MPIO garde `MPID` parce que c'est la valeur exacte de mon test de régression.

J'ai aussi vérifié le parcours complet dans Streamlit et Telegram : recherche dans le manuel, historique MCP simulé, ticket ouvert simulé, approbation humaine, puis création d'un ticket simulé.

## Structure du projet

```text
app.py                         Interface Streamlit
demo_agent.py                  Démo agent dans le terminal
src/maintidoc/documents.py     PDF vers documents LangChain et images
src/maintidoc/embeddings.py    BGE-M3 et CLIP
src/maintidoc/vectorstores.py  Qdrant, indexation et retrievers
src/maintidoc/retrieval.py     Fusion RRF et reranking
src/maintidoc/evidence.py      Construction des preuves
src/maintidoc/generation.py    Prompt, Qwen2.5-VL, Pydantic et citations
src/maintidoc/graph.py         Graphes LangGraph de recherche et génération
src/maintidoc/tools.py         Outil search_maintidoc
src/maintidoc/agent.py         Agent LangGraph et approbation humaine
src/maintidoc/mcp_server.py    Serveur MCP officiel
src/maintidoc/mcp_client.py    Client MCP officiel
src/maintidoc/agent_service.py Pont entre les interfaces et l'agent
src/maintidoc/telegram_bot.py  Bot Telegram avec aiogram
```

## Lancer la démo Streamlit

Il faut Docker, Ollama et `uv`.

```powershell
docker compose up -d
uv sync
ollama pull hf.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF:Q4_K_M
uv run streamlit run app.py
```

Je place le manuel PDF à la racine du projet avant de lancer la recherche.

## Lancer l'agent dans Streamlit

L'agent utilise Mistral, car le modèle Qwen2.5-VL installé dans Ollama n'a pas la capacité `tools`. Qwen reste utilisé pour la génération multimodale dans Streamlit.

```powershell
ollama pull mistral
```

Terminal 1 :

```powershell
uv run python -m maintidoc.mcp_server
```

Terminal 2 :

```powershell
uv run streamlit run app.py
```

J'ouvre ensuite l'onglet **Agent maintenance**, je lance l'agent, puis j'approuve ou je refuse le ticket proposé. Le service `src/maintidoc/agent_service.py` relie Streamlit au graphe agent et reprend le graphe après ma décision.

Je garde aussi une démo terminal :

```powershell
uv run python demo_agent.py --skip-index
```

`--skip-index` réutilise les index Qdrant déjà créés. Sans cette option, la démo vérifie et crée les index si besoin.

## Lancer le bot Telegram

Je crée un bot avec BotFather, puis je copie `.env.example` en `.env` local et je remplis :

```text
TELEGRAM_BOT_TOKEN=
TELEGRAM_ALLOWED_USER_IDS=
```

Le vrai token reste dans `.env`, hors Git. Si mon identifiant n'est pas encore autorisé, `/start` me l'affiche pour que je l'ajoute à `TELEGRAM_ALLOWED_USER_IDS`.

Terminal 1 :

```powershell
uv run python -m maintidoc.mcp_server
```

Terminal 2 :

```powershell
uv run python -m maintidoc.telegram_bot
```

Je peux ensuite envoyer une question au bot. Il consulte le manuel, l'historique et les tickets via l'agent, puis affiche les boutons **Approuver** et **Refuser** avant la création du ticket.

## Sécurité et limites

La validation des citations est structurelle : je vérifie que l'identifiant et la page existent dans les preuves. Elle ne prouve pas que chaque citation soutient vraiment chaque phrase.

Le reranking se fait par page. Pour MPIO, la page 9 peut passer avant la page 3, alors que la définition est page 3 et que la page 9 contient surtout un index. Un reranking par passage serait plus fin.

La mémoire de l'agent utilise `InMemorySaver`. Elle conserve la conversation pendant la session, mais elle disparaît après redémarrage.

FastAPI, la photo Telegram, le fine-tuning du reranker et l'évaluation complète restent à faire.

