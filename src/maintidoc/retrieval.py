"""Je fusionne les recherches et je reranke les pages candidates.

La fusion reste par page : c'est la règle qui relie une figure à son
explication. Le reranker LangChain reçoit ensuite un Document par page.
"""

import re

import streamlit as st
from langchain_community.cross_encoders.huggingface import HuggingFaceCrossEncoder
from langchain_core.documents import Document

RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


def fuse_pages_rrf(text_hits, visual_hits, k: int = 60):
    totals, contributors = {}, {}
    for source, hits in [("texte", text_hits), ("visuel", visual_hits)]:
        pages_seen = set()
        for hit in hits:
            page = hit["page"]
            if page in pages_seen:
                continue
            pages_seen.add(page)
            totals[page] = totals.get(page, 0) + 1.0 / (k + hit["rank"])
            contributors.setdefault(page, []).append(source)
    return [
        {"page": page, "rrf": score, "sources": sorted(set(contributors[page]))}
        for page, score in sorted(totals.items(), key=lambda item: -item[1])
    ]


def _compact(text: str, max_chars: int = 2400) -> str:
    return re.sub(r"\s+", " ", text).strip()[:max_chars]


def build_page_documents(candidates, documents: list[Document]):
    page_documents = []
    for candidate in candidates:
        parts = [
            document.page_content.strip()
            for document in documents
            if document.metadata.get("page") == candidate["page"]
            and document.page_content.strip()
        ]
        page_documents.append(
            Document(
                page_content=_compact("\n\n".join(parts)),
                metadata=dict(candidate),
            )
        )
    return page_documents


@st.cache_resource(show_spinner="Chargement du reranker…")
def get_cross_encoder() -> HuggingFaceCrossEncoder:
    return HuggingFaceCrossEncoder(model_name=RERANKER_MODEL)


def rerank_pages(question: str, candidates, documents: list[Document], top_n: int):
    page_documents = build_page_documents(candidates, documents)
    scored_documents = [doc for doc in page_documents if doc.page_content]
    scores = get_cross_encoder().score(
        [(question, document.page_content) for document in scored_documents]
    )
    score_by_page = {
        document.metadata["page"]: float(score)
        for document, score in zip(scored_documents, scores, strict=True)
    }
    reranked = []
    for candidate in candidates:
        item = dict(candidate)
        item["rerank"] = score_by_page.get(candidate["page"])
        reranked.append(item)
    reranked.sort(
        key=lambda item: (
            item["rerank"] is not None,
            item["rerank"] if item["rerank"] is not None else item["rrf"],
        ),
        reverse=True,
    )
    return reranked[:top_n]
