"""Je relie l'agent LangGraph à l'interface Streamlit.

Streamlit affiche les boutons. Ce service ouvre la connexion MCP,
construit les outils, lance l'agent et reprend le graphe après
l'approbation humaine.
"""

from contextlib import asynccontextmanager

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from maintidoc.agent import build_agent
from maintidoc.mcp_client import load_mcp_tools
from maintidoc.tools import make_search_tool

MCP_URL = "http://127.0.0.1:2222/mcp"
AGENT_MODEL = "mistral:latest"


@asynccontextmanager
async def _build_agent(documents, images, document_sha, checkpointer):
    # Je rouvre MCP à chaque appel Streamlit. Le checkpointer, lui,
    # reste le même pour reprendre exactement le graphe interrompu.
    async with load_mcp_tools(MCP_URL) as mcp_tools:
        tools = [make_search_tool(documents, images, document_sha), *mcp_tools]
        yield build_agent(AGENT_MODEL, tools, checkpointer=checkpointer)


async def run_agent(question, documents, images, document_sha, thread_id):
    """Je lance une nouvelle conversation agent et je rends son état."""
    checkpointer = InMemorySaver()
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 20,
    }
    async with _build_agent(documents, images, document_sha, checkpointer) as agent:
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content=question)]},
            config=config,
        )
    return result, checkpointer


async def resume_agent(
    approved,
    documents,
    images,
    document_sha,
    thread_id,
    checkpointer,
):
    """Je reprends le graphe après le clic Approuver ou Refuser."""
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 20,
    }
    async with _build_agent(documents, images, document_sha, checkpointer) as agent:
        result = await agent.ainvoke(
            Command(resume={"approved": approved}),
            config=config,
        )
    return result
