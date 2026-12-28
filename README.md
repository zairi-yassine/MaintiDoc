<div align="center">

# MaintiDoc

### Le manuel SAN, les preuves et l'historique. Dans une seule interface.

**RAG multimodal + agent LangGraph + MCP**, avec approbation humaine avant chaque ticket.

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C?style=for-the-badge)](https://www.langchain.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agent-FF6B35?style=for-the-badge)](https://www.langchain.com/langgraph)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector_Search-DC244C?style=for-the-badge)](https://qdrant.tech/)
[![MCP](https://img.shields.io/badge/MCP-Official_Server-5B5BD6?style=for-the-badge)](https://modelcontextprotocol.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Telegram](https://img.shields.io/badge/Telegram-Bot-26A5E4?style=for-the-badge&logo=telegram&logoColor=white)](https://telegram.org/)

### [Ouvrir l'architecture interactive](https://zairi-yassine.github.io/MaintiDoc/architecture-archify.html)

</div> 

![MaintiDoc dans Streamlit](docs/assets/streamlit-agent-v2.png)

> Le technicien pose sa question. MaintiDoc cherche dans le manuel, consulte l'historique et les tickets, puis propose une action. Rien n'est créé sans son accord.

| Chercher | Prouver | Agir |
|---|---|---|
| Texte du manuel avec BGE-M3, schémas avec CLIP | Pages, extraits et identifiants de citation visibles | Ticket proposé, puis **Approuver** ou **Refuser** |
| Fusion RRF par page et reranker cross-encoder | Réponse Qwen2.5-VL structurée avec Pydantic | Jeton lié au contenu exact et création idempotente |

## Le scénario

```text
« Le voyant orange est allumé sur SAN-LAB-2000. »

1. search_maintidoc retrouve les pages utiles du manuel.
2. get_equipment_history consulte les interventions passées.
3. get_open_tickets vérifie si le problème est déjà suivi.
4. L'agent propose un ticket.
5. Le technicien approuve ou refuse.
6. create_ticket ne s'exécute qu'après cette décision.
```

Le même agent répond dans **Streamlit** et dans **Telegram**. Dans les deux cas, l'humain garde le dernier mot.

## Vue d'ensemble

<p align="center">
  <img src="docs/assets/infographie-maintidoc-v2.png" alt="Infographie MaintiDoc" width="640">
</p>

## Comment ça marche

### 1. Retrouver les bonnes pages

Je transforme le PDF en documents LangChain. Le texte et les tableaux sont indexés avec **BGE-M3**. Les schémas passent par **CLIP**. Les deux recherches vivent dans des collections Qdrant séparées, puis je fusionne leurs résultats par page avec **RRF**. Un reranker cross-encoder remet ensuite les pages candidates dans le bon ordre.

```text
PDF → Document → splitter → BGE-M3 + CLIP → Qdrant
    → retrievers → RRF par page → reranker → preuves citées
```

### 2. Répondre avec des preuves

Dans l'onglet **RAG documentaire**, les pages trouvées s'affichent avant la génération. Qwen2.5-VL reçoit ensuite la question, les extraits et les images sélectionnées. Sa réponse suit un schéma Pydantic et chaque citation est contrôlée contre les preuves réellement récupérées.

### 3. Passer du RAG à l'agent

J'expose la recherche comme outil LangChain :

```python
@tool
def search_maintidoc(question: str, visual_query: str) -> str:
    ...
```

Mistral choisit les outils avec `bind_tools`. LangGraph orchestre la boucle avec `tools_condition`, `ToolNode`, une mémoire `InMemorySaver` et un interrupt d'approbation humaine.

### 4. Brancher l'historique et les tickets avec MCP

Le serveur utilise `MCPServer` officiel, sans FastMCP. Le client passe par `ClientSession` et `streamable_http_client`.

| Outil MCP | Rôle |
|---|---|
| `get_equipment_history` | Lire l'historique de l'équipement |
| `get_open_tickets` | Lire les tickets encore ouverts |
| `create_ticket` | Créer un ticket après approbation |

Les données de démonstration sont simulées et marquées `simulated: true`.

## Résultats vérifiés

| Test | Résultat |
|---|---|
| Voyant orange sur SAN-LAB 2000 | Pages **5, 2, 7**, sources texte et visuelles |
| Définition de MPIO | Pages **9, 3, 1** |
| Parcours Streamlit | Manuel, historique, tickets, approbation, création simulée |
| Parcours Telegram | Même flux, avec boutons **Approuver / Refuser** |
| Répétition d'une création approuvée | Même ticket retourné, pas de doublon |

La requête visuelle du test MPIO garde volontairement `MPID`, parce que c'est l'entrée exacte de ma régression.

## Stack

| Partie | Choix |
|---|---|
| Interface | Streamlit, Telegram avec aiogram |
| RAG | LangChain, BGE-M3, CLIP, Qdrant |
| Classement | RRF par page, reranker cross-encoder |
| Génération | Qwen2.5-VL via Ollama, Pydantic |
| Agent | LangGraph, Mistral, `bind_tools`, `ToolNode` |
| Outils externes | MCP officiel, `MCPServer`, `ClientSession` |
| Sécurité d'action | Interrupt, approbation humaine, jeton HMAC, idempotence |

## Lancer MaintiDoc

Il faut Docker, Ollama et `uv`. Le manuel PDF de démonstration reste local, à la racine du projet.

```powershell
docker compose up -d
uv sync
ollama pull hf.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF:Q4_K_M
ollama pull mistral
uv run streamlit run app.py
```

Pour l'agent, je lance aussi le serveur MCP dans un deuxième terminal :

```powershell
uv run python -m maintidoc.mcp_server
```

<details>
<summary><strong>Démo terminal et bot Telegram</strong></summary>

Démo agent dans le terminal :

```powershell
uv run python demo_agent.py --skip-index
```

Bot Telegram :

```powershell
# Copier .env.example en .env, puis remplir le token et les IDs autorisés.
uv run python -m maintidoc.telegram_bot
```

Le token reste dans `.env`, hors Git. Les utilisateurs non autorisés sont refusés.

</details>

<details>
<summary><strong>Structure du projet</strong></summary>

```text
app.py                         Interface Streamlit
demo_agent.py                  Démo agent dans le terminal
src/maintidoc/documents.py     PDF vers documents LangChain et images
src/maintidoc/embeddings.py    BGE-M3 et CLIP
src/maintidoc/vectorstores.py  Qdrant, indexation et retrievers
src/maintidoc/retrieval.py     Fusion RRF et reranking
src/maintidoc/evidence.py      Construction des preuves
src/maintidoc/generation.py    Prompt, Qwen2.5-VL, Pydantic et citations
src/maintidoc/graph.py         Graphes de recherche et de génération
src/maintidoc/tools.py         Outil search_maintidoc
src/maintidoc/agent.py         Agent LangGraph et approbation humaine
src/maintidoc/mcp_server.py    Serveur MCP officiel
src/maintidoc/mcp_client.py    Client MCP officiel
src/maintidoc/agent_service.py Pont entre les interfaces et l'agent
src/maintidoc/telegram_bot.py  Bot Telegram
```

</details>

## Limites assumées

- Les données MCP sont simulées.
- La validation des citations vérifie l'existence de la preuve, pas encore le soutien sémantique de chaque phrase.
- Le reranking travaille par page. Un reranking par passage serait plus fin.
- La mémoire de l'agent vit en RAM avec `InMemorySaver`.
- FastAPI, la photo Telegram, le fine-tuning du reranker et l'évaluation complète restent à faire.

MaintiDoc ne pilote pas le matériel et ne remplace pas le diagnostic d'un technicien qualifié. Il lui donne les bonnes pages, le contexte et une action à valider.
