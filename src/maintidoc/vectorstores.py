"""J'indexe et je cherche avec les vector stores LangChain.

Je garde deux collections Qdrant séparées. Les nouvelles collections ont
le suffixe _lc pour ne pas mélanger l'ancien payload manuel avec celui
de LangChain.
"""

import uuid

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

from maintidoc.config import TEXT_CORPUS_VERSION
from maintidoc.embeddings import get_clip_embeddings, get_text_embeddings

QDRANT_URL = "http://localhost:6333"
TEXT_COLLECTION = "maintidoc_text_lc"
IMAGE_COLLECTION = "maintidoc_images_lc"
TEXT_VECTOR_SIZE = 1024
IMAGE_VECTOR_SIZE = 512


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


def _ensure_collection(client, name: str, vector_size: int) -> None:
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=vector_size, distance=models.Distance.COSINE
            ),
        )


def _document_filter(document_sha: str, corpus_version: str | None = None):
    conditions = [
        models.FieldCondition(
            key="metadata.document_sha", match=models.MatchValue(value=document_sha)
        )
    ]
    if corpus_version:
        conditions.append(
            models.FieldCondition(
                key="metadata.corpus_version",
                match=models.MatchValue(value=corpus_version),
            )
        )
    return models.Filter(must=conditions)


def _count(client, collection: str, document_sha: str, corpus_version=None) -> int:
    return client.count(
        collection_name=collection,
        count_filter=_document_filter(document_sha, corpus_version),
        exact=True,
    ).count


def _point_id(*parts) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "maintidoc:" + ":".join(map(str, parts))))


def get_text_vectorstore() -> QdrantVectorStore:
    client = get_qdrant_client()
    _ensure_collection(client, TEXT_COLLECTION, TEXT_VECTOR_SIZE)
    return QdrantVectorStore(
        client=client,
        collection_name=TEXT_COLLECTION,
        embedding=get_text_embeddings(),
    )


def get_image_vectorstore() -> QdrantVectorStore:
    client = get_qdrant_client()
    _ensure_collection(client, IMAGE_COLLECTION, IMAGE_VECTOR_SIZE)
    return QdrantVectorStore(
        client=client,
        collection_name=IMAGE_COLLECTION,
        embedding=get_clip_embeddings(),
    )


def index_text_documents(documents: list[Document], document_sha: str):
    """Je découpe avec LangChain, puis j'ajoute les chunks à Qdrant."""
    store = get_text_vectorstore()
    existing = _count(
        store.client, TEXT_COLLECTION, document_sha, TEXT_CORPUS_VERSION
    )
    if existing:
        return existing, False

    prepared = []
    for document in documents:
        metadata = dict(document.metadata)
        metadata["document_sha"] = document_sha
        metadata["corpus_version"] = TEXT_CORPUS_VERSION
        metadata["embedding_model"] = "BAAI/bge-m3"
        prepared.append(Document(page_content=document.page_content, metadata=metadata))

    splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=20)
    chunks = splitter.split_documents(prepared)

    counts = {}
    ids = []
    for chunk in chunks:
        evidence_id = chunk.metadata["evidence_id"]
        chunk_index = counts.get(evidence_id, 0)
        counts[evidence_id] = chunk_index + 1
        chunk.metadata["chunk_index"] = chunk_index
        ids.append(_point_id(document_sha, evidence_id, chunk_index))

    store.add_documents(chunks, ids=ids)
    return len(chunks), True


def index_image_records(images: list[dict], document_sha: str):
    """J'encode les images avec CLIP et je les ajoute au vector store."""
    if not images:
        return 0, False
    store = get_image_vectorstore()
    existing = _count(store.client, IMAGE_COLLECTION, document_sha)
    if existing:
        return existing, False

    clip = get_clip_embeddings()
    vectors = clip.embed_images([image["bytes"] for image in images])
    documents = []
    ids = []
    for image in images:
        documents.append(
            Document(
                page_content=f"Image {image['id']} page {image['page']}",
                metadata={
                    "evidence_id": image["id"],
                    "page": image["page"],
                    "type": "image",
                    "document": image["document"],
                    "document_sha": document_sha,
                    "width": image["width"],
                    "height": image["height"],
                    "embedding_model": "sentence-transformers/clip-ViT-B-32",
                },
            )
        )
        ids.append(_point_id(document_sha, image["id"]))

    # Je stocke les vecteurs CLIP image dans le format payload LangChain.
    # Le texte stocké sert de libellé ; la recherche se fait sur le vecteur image.
    store.client.upsert(
        collection_name=IMAGE_COLLECTION,
        points=[
            models.PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "page_content": document.page_content,
                    "metadata": document.metadata,
                },
            )
            for point_id, vector, document in zip(ids, vectors, documents, strict=True)
        ],
    )
    return len(documents), True


def search_text(question: str, document_sha: str, top_k: int = 8):
    retriever = get_text_vectorstore().as_retriever(
        search_kwargs={
            "k": top_k,
            "filter": _document_filter(document_sha, TEXT_CORPUS_VERSION),
        }
    )
    documents = retriever.invoke(question)
    return [
        {
            "id": document.metadata.get("evidence_id"),
            "page": int(document.metadata.get("page", 0)),
            "rank": rank,
            "type": document.metadata.get("type"),
        }
        for rank, document in enumerate(documents, 1)
    ]


def search_images(visual_query: str, document_sha: str, top_k: int = 6):
    retriever = get_image_vectorstore().as_retriever(
        search_kwargs={"k": top_k, "filter": _document_filter(document_sha)}
    )
    documents = retriever.invoke(visual_query)
    return [
        {
            "id": document.metadata.get("evidence_id"),
            "page": int(document.metadata.get("page", 0)),
            "rank": rank,
            "type": "image",
        }
        for rank, document in enumerate(documents, 1)
    ]
