from qdrant_client import QdrantClient, models

TEXT_COLLECTION = "maintidoc_text"
IMAGE_COLLECTION = "maintidoc_images"

TEXT_VECTOR_SIZE = 1024   # BGE-M3
IMAGE_VECTOR_SIZE = 512   # CLIP ViT-B/32


def get_client() -> QdrantClient:
    return QdrantClient(url="http://localhost:6333")


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
) -> bool:
    if client.collection_exists(collection_name):
        return False

    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE,
        ),
    )
    return True


def ensure_collections(client: QdrantClient | None = None) -> dict[str, bool]:
    client = client or get_client()

    return {
        TEXT_COLLECTION: ensure_collection(
            client, TEXT_COLLECTION, TEXT_VECTOR_SIZE
        ),
        IMAGE_COLLECTION: ensure_collection(
            client, IMAGE_COLLECTION, IMAGE_VECTOR_SIZE
        ),
    }


if __name__ == "__main__":
    print(ensure_collections())