"""Indexation et recherche multimodale.

Je regroupe ici BGE-M3 pour le texte, CLIP pour les images, leur
indexation dans Qdrant et la fusion RRF au niveau des pages.
"""

import io

import numpy as np
import streamlit as st
from PIL import Image

from maintidoc.config import TEXT_CORPUS_VERSION
from maintidoc.qdrant_store import (
    IMAGE_COLLECTION,
    IMAGE_VECTOR_SIZE,
    TEXT_COLLECTION,
    TEXT_VECTOR_SIZE,
    count_document_points,
    ensure_collections,
    get_client,
    make_point,
    make_point_id,
    search_points,
    upsert_points,
)


@st.cache_resource(show_spinner='Chargement de BGE-M3…')
def get_text_embedding_model():
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    return HuggingFaceEmbedding(model_name='BAAI/bge-m3', device='cpu')


def index_text_records(records, document_sha: str):
    client = get_client()
    ensure_collections(client)

    existing = count_document_points(
    client,
    TEXT_COLLECTION,
    document_sha,
    TEXT_CORPUS_VERSION,
    )

    if existing:
        return existing, False

    from llama_index.core import Document
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.schema import MetadataMode

    documents = [
        Document(
            text=record['text'],
            metadata={
                'evidence_id': record['id'],
                'document': record['document'],
                'document_sha': document_sha,
                'corpus_version': TEXT_CORPUS_VERSION,
                'page': record['page'],
                'type': record['type'],
            },
        )
        for record in records
    ]

    splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=20)
    nodes = splitter.get_nodes_from_documents(documents)
    texts = [node.get_content(metadata_mode=MetadataMode.NONE) for node in nodes]

    embedding_model = get_text_embedding_model()
    vectors = embedding_model.get_text_embedding_batch(texts, show_progress=False)

    chunk_counts = {}
    points = []
    for node, text, vector in zip(nodes, texts, vectors, strict=True):
        if len(vector) != TEXT_VECTOR_SIZE:
            raise ValueError(
                f'BGE-M3 vector size {len(vector)}, expected {TEXT_VECTOR_SIZE}'
            )

        metadata = node.metadata
        evidence_id = metadata['evidence_id']
        chunk_index = chunk_counts.get(evidence_id, 0)
        chunk_counts[evidence_id] = chunk_index + 1

        payload = {
            **metadata,
            'chunk_index': chunk_index,
            'text': text,
            'embedding_model': 'BAAI/bge-m3',
        }
        points.append(
            make_point(
                make_point_id(document_sha, evidence_id, chunk_index),
                vector,
                payload,
            )
        )

    upsert_points(client, TEXT_COLLECTION, points)
    return len(points), True


def text_search(query: str, document_sha: str, top_k=8):
    embedding_model = get_text_embedding_model()
    vector = embedding_model.get_query_embedding(query)
    hits = search_points(
    get_client(),
    TEXT_COLLECTION,
    vector,
    document_sha,
    top_k,
    TEXT_CORPUS_VERSION,
    )

    return [
        {
            'id': hit.payload.get('evidence_id'),
            'page': int(hit.payload.get('page', 0)),
            'rank': rank,
            'score': float(hit.score),
            'type': hit.payload.get('type'),
        }
        for rank, hit in enumerate(hits, 1)
    ]


@st.cache_resource(show_spinner='Chargement de CLIP…')
def get_clip():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('sentence-transformers/clip-ViT-B-32', device='cpu')


@st.cache_data(show_spinner='Calcul des embeddings visuels…')
def index_image_records(records, document_sha: str):
    if not records:
        return 0, False

    client = get_client()
    ensure_collections(client)

    existing = count_document_points(client, IMAGE_COLLECTION, document_sha)
    if existing:
        return existing, False

    clip = get_clip()
    pil_images = [
        Image.open(io.BytesIO(record['bytes'])).convert('RGB')
        for record in records
    ]
    vectors = np.asarray(
        clip.encode(
            pil_images,
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )

    points = []
    for record, vector in zip(records, vectors, strict=True):
        if len(vector) != IMAGE_VECTOR_SIZE:
            raise ValueError(
                f'CLIP vector size {len(vector)}, expected {IMAGE_VECTOR_SIZE}'
            )

        payload = {
            'evidence_id': record['id'],
            'document': record['document'],
            'document_sha': document_sha,
            'page': record['page'],
            'type': 'image',
            'width': record['width'],
            'height': record['height'],
            'embedding_model': 'sentence-transformers/clip-ViT-B-32',
        }
        points.append(
            make_point(
                make_point_id(document_sha, record['id']),
                vector.tolist(),
                payload,
            )
        )

    upsert_points(client, IMAGE_COLLECTION, points)
    return len(points), True


def image_search(query: str, document_sha: str, top_k=6):
    clip = get_clip()
    vector = np.asarray(
        clip.encode([query], normalize_embeddings=True),
        dtype=np.float32,
    )[0]

    hits = search_points(
        get_client(),
        IMAGE_COLLECTION,
        vector.tolist(),
        document_sha,
        top_k,
    )

    return [
        {
            'id': hit.payload.get('evidence_id'),
            'page': int(hit.payload.get('page', 0)),
            'rank': rank,
            'score': float(hit.score),
            'type': 'image',
        }
        for rank, hit in enumerate(hits, 1)
    ]


def fuse_rrf(text_hits, visual_hits, k=60):
    # Fusion au niveau des pages, utile pour réunir figures et explications proches.
    totals = {}
    contributors = {}
    for source, hits in [('texte', text_hits), ('visuel', visual_hits)]:
        pages_seen = set()
        for h in hits:
            p = h['page']
            if p in pages_seen:
                continue
            pages_seen.add(p)
            totals[p] = totals.get(p, 0) + 1.0 / (k + h['rank'])
            contributors.setdefault(p, []).append(source)
    return [{'page': p, 'rrf': s, 'sources': sorted(set(contributors[p]))}
            for p, s in sorted(totals.items(), key=lambda x: -x[1])]
