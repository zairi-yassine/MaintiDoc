"""Je transforme le RAG LangChain en outil que l'agent peut choisir."""

import json

from langchain_core.tools import tool

from maintidoc.graph import build_search_graph


def make_search_tool(documents, images, document_sha: str):
    """Je ferme l'outil sur le manuel chargé, pour ne pas exposer ces détails au modèle."""

    @tool
    def search_maintidoc(question: str, visual_query: str) -> str:
        """Cherche dans le manuel SAN et retourne les pages et preuves avec leurs IDs de citation."""
        result = build_search_graph().invoke(
            {
                "question": question,
                "visual_query": visual_query,
                "document_sha": document_sha,
                "documents": documents,
                "images": images,
                "top_pages": 3,
                "max_images": 1,
            }
        )
        return json.dumps(
            {
                "pages": result["merged"],
                "rerank_status": result["rerank_status"],
                "evidence": result["evidence"],
            },
            ensure_ascii=False,
        )

    return search_maintidoc
