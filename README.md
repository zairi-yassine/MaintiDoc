# MaintiDoc

Je construis MaintiDoc pour aider un technicien de maintenance SAN à retrouver une information dans un manuel, avec les pages qui justifient la réponse. Le projet ne pilote pas le matériel. Il ne remplace pas non plus le diagnostic d'un technicien qualifié.

Le manuel utilisé dans la démo est fictif : `Manuel_Maintenance_SAN_Projet_Integrateur.pdf`. Je le garde en local, hors du dépôt.

## Ce que fait l'application

La chaîne RAG est construite avec LangChain :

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

LangGraph organise la recherche et la génération dans `src/maintidoc/graph.py`. L'interface Streamlit a deux onglets. Dans **RAG documentaire**, je montre d'abord les pages trouvées, puis je génère la réponse avec Qwen. Comme ça, on voit les preuves avant de lire la réponse du modèle. Dans **Agent maintenance**, Mistral choisit les outils, consulte le manuel et MCP, puis demande l'approbation humaine avant de créer un ticket.

J'ai aussi ajouté un agent LangGraph dans `src/maintidoc/agent.py`. Il peut appeler le RAG comme outil avec `@tool search_maintidoc`. Pour l'historique et les tickets, il passe par un serveur MCP officiel construit avec `MCPServer`, pas FastMCP.

Les outils MCP sont :

- `get_equipment_history`
- `get_open_tickets`
- `create_ticket`

Les données MCP sont simulées et marquées `simulated: true`. Un ticket n'est créé qu'après approbation humaine. Le jeton d'approbation est lié au contenu exact du ticket, et une répétition du même contenu retourne le même ticket.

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

## Tests que j'utilise

Voyant orange :

```text
Question : Que signifie le voyant orange sur le SAN-LAB 2000 ?
Recherche visuelle : orange warning LED storage array front panel
Pages attendues : 5, 2, 7
```

MPIO :

```text
Question : Que veut dire MPIO dans l'architecture SAN ?
Recherche visuelle : SAN architecture MPID diagram
Pages attendues : 9, 3, 1
```

La recherche visuelle MPIO garde `MPID` parce que c'est la valeur exacte de mon test de régression.

## Limites

La validation des citations est structurelle : je vérifie que l'identifiant et la page existent dans les preuves. Elle ne prouve pas que chaque citation soutient vraiment chaque phrase.

Le reranking se fait par page. Pour MPIO, la page 9 peut passer avant la page 3, alors que la définition est page 3 et que la page 9 contient surtout un index. Un reranking par passage serait plus fin.

L'agent utilise Mistral pour choisir ses outils. Qwen2.5-VL reste dans l'onglet RAG pour la génération multimodale. FastAPI, la photo Telegram, le fine-tuning du reranker et l'évaluation complète restent à faire.
