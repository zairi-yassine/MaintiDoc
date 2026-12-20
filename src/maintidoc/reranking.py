"""Reranking des pages candidates.

Après la fusion RRF, je relis le texte de chaque page candidate avec
la question pour choisir les pages les plus pertinentes.
"""

import re

import streamlit as st


def compact(text: str, n=1200):
    return re.sub(r'\s+', ' ', text).strip()[:n]

RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


@st.cache_resource(show_spinner="Chargement du reranker…")
def get_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL, device="cpu")


def page_text_for_rerank(page, texts, tables, max_chars=2400):
    parts = []

    for record in [*texts, *tables]:
        if record["page"] == page and record.get("text"):
            parts.append(record["text"].strip())

    return compact("\n\n".join(parts), max_chars)


def rerank_pages(question, candidates, texts, tables):
    if not candidates:
        return []

    page_texts = [
        page_text_for_rerank(candidate["page"], texts, tables)
        for candidate in candidates
    ]

    pairs = [
        (question, page_text)
        for page_text in page_texts
        if page_text
    ]
    scores = iter(get_reranker().predict(pairs)) if pairs else iter([])

    reranked = []
    for candidate, page_text in zip(candidates, page_texts):
        item = dict(candidate)
        item["rerank"] = float(next(scores)) if page_text else None
        reranked.append(item)

    return sorted(
        reranked,
        key=lambda item: (
            item["rerank"] is not None,
            item["rerank"] if item["rerank"] is not None else item["rrf"],
        ),
        reverse=True,
    )
