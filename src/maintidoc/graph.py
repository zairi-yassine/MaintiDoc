"""J'orchestre MaintiDoc avec LangGraph.

L'état est le daftar partagé. Chaque nœud lit les clés dont il a besoin
et rend seulement sa mise à jour. Je garde deux graphes : recherche puis
génération, pour montrer les preuves avant de générer la réponse.
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from maintidoc.evidence import build_evidence
from maintidoc.generation import generate_answer, validate_citations
from maintidoc.retrieval import fuse_pages_rrf, rerank_pages
from maintidoc.vectorstores import search_images, search_text


class SearchState(TypedDict, total=False):
    question: str
    visual_query: str
    document_sha: str
    documents: list
    images: list
    top_pages: int
    max_images: int
    text_hits: list
    visual_hits: list
    candidates: list
    merged: list
    rerank_status: str
    evidence: list
    selected_images: list


class AnswerState(TypedDict, total=False):
    question: str
    evidence: list
    images: list
    model: str
    num_ctx: int
    num_predict: int
    raw: str
    parsed: dict | None
    json_valid: bool
    citations: list


def _search_text(state: SearchState):
    return {"text_hits": search_text(state["question"], state["document_sha"])}


def _search_images(state: SearchState):
    if not state.get("images"):
        return {"visual_hits": []}
    return {
        "visual_hits": search_images(state["visual_query"], state["document_sha"])
    }


def _fuse_rrf(state: SearchState):
    candidates = fuse_pages_rrf(state["text_hits"], state["visual_hits"])[:8]
    return {"candidates": candidates}


def _rerank(state: SearchState):
    try:
        merged = rerank_pages(
            state["question"],
            state["candidates"],
            state["documents"],
            state["top_pages"],
        )
        return {"merged": merged, "rerank_status": "Reranker appliqué après RRF."}
    except Exception as error:
        return {
            "merged": state["candidates"][: state["top_pages"]],
            "rerank_status": (
                "Reranker indisponible ; classement RRF conservé : "
                f"{type(error).__name__}: {error}"
            ),
        }


def _build_evidence(state: SearchState):
    evidence, selected_images = build_evidence(
        state["merged"],
        state["documents"],
        state["images"],
        max_images=state["max_images"],
    )
    return {"evidence": evidence, "selected_images": selected_images}


def build_search_graph():
    graph = StateGraph(SearchState)
    graph.add_node("search_text", _search_text)
    graph.add_node("search_images", _search_images)
    graph.add_node("fuse_rrf", _fuse_rrf)
    graph.add_node("rerank", _rerank)
    graph.add_node("build_evidence", _build_evidence)
    graph.add_edge(START, "search_text")
    graph.add_edge("search_text", "search_images")
    graph.add_edge("search_images", "fuse_rrf")
    graph.add_edge("fuse_rrf", "rerank")
    graph.add_edge("rerank", "build_evidence")
    graph.add_edge("build_evidence", END)
    return graph.compile()


def _generate_answer(state: AnswerState):
    return generate_answer(
        state["question"],
        state["evidence"],
        state["images"],
        state["model"],
        state["num_ctx"],
        state["num_predict"],
    )


def _validate_citations(state: AnswerState):
    if not state.get("json_valid") or not state.get("parsed"):
        return {"citations": []}
    return {"citations": validate_citations(state["parsed"], state["evidence"])}


def build_answer_graph():
    graph = StateGraph(AnswerState)
    graph.add_node("generate_answer", _generate_answer)
    graph.add_node("validate_citations", _validate_citations)
    graph.add_edge(START, "generate_answer")
    graph.add_edge("generate_answer", "validate_citations")
    graph.add_edge("validate_citations", END)
    return graph.compile()



