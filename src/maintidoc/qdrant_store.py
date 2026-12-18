from qdrant_client import QdrantClient, models
import uuid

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
"""Hadi katssayeb carte d’identité dyal kol chunk.
Katakhoud:
document_sha: identité dyal PDF
evidence_id: b7al P05-TEXT
chunk_index: ila page t9assmat l bzzaf dyal chunks, hada ra9m chunk"""

def make_point_id(document_sha: str, evidence_id: str, chunk_index: int = 0) -> str:
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"maintidoc:{document_sha}:{evidence_id}:{chunk_index}",
        )
    )

"""Hadi katjma3 3 7wayej f point wa7ed li Qdrant kayfhem:
id: chkoun houwa had chunk
vector: lma3na dyal texte b chiffres
payload: informations bach n3arfo document, page w type dyal citation"""
def make_point(point_id: str, vector: list[float], payload: dict) -> models.PointStruct:
    return models.PointStruct(id=point_id, vector=vector, payload=payload)



"""Hadi katssayeb condition dyal filtrage:
3lach? Ila Qdrant fih jouj manuels,
ma bghinach résultats dyal manuel akhor ydkhlou f recherche dyal had manuel.
must ma3naha: had condition obligatoire."""
def document_filter(
    document_sha: str,
    corpus_version: str | None = None,
) -> models.Filter:
    conditions = [
        models.FieldCondition(
            key="document_sha",
            match=models.MatchValue(value=document_sha),
        )
    ]

    if corpus_version is not None:
        conditions.append(
            models.FieldCondition(
                key="corpus_version",
                match=models.MatchValue(value=corpus_version),
            )
        )

    return models.Filter(must=conditions)



"""Hadi katsouwel Qdrant:
Ch7al men point 3ndek deja dyal had PDF f had collection?
Ila rajja3 0: PDF mazal ma t’indexach, khassna n7asbo embeddings w ndiru upsert.
Ila rajja3 b7al 42: PDF deja m’indexé, ma n3awdouch embeddings."""
def count_document_points(
    client: QdrantClient,
    collection_name: str,
    document_sha: str,
    corpus_version: str | None = None,
) -> int:
    return client.count(
        collection_name=collection_name,
        count_filter=document_filter(document_sha, corpus_version),
        exact=True,
    ).count


"""Hadi hiya li katsifet points l Qdrant
Ila points khawya, ma katdir walou.
Ila point jdid, Qdrant kayzidou.
Ila ID deja kayn, Qdrant kaybeddel lqdim.
wait=True ma3naha: tsanna hatta Qdrant y2akked belli salat l’opération."""
def upsert_points(
    client: QdrantClient,
    collection_name: str,
    points: list[models.PointStruct],
) -> None:
    if points:
        client.upsert(collection_name=collection_name, points=points, wait=True)



"""Hadi katdir recherche sémantique f Qdrant.

Katakhoud embedding dyal sou2al, w kat9alleb 3la points li 9rab lih f lma3na:
collection_name: fin ghadi n9albo, hna texte
vector: embedding dyal sou2al
document_filter: ghir points dyal had PDF
limit=8: rajja3 a7san 8 résultats
with_payload=True: rajja3 m3a kol résultat page, evidence ID w type
Résultat kaykoun points  mratbin  men a9rab wa7ed l sou2al l ab3ad wa7ed, w kol wa7ed 3ndo score."""
def search_points(
    client: QdrantClient,
    collection_name: str,
    vector: list[float],
    document_sha: str,
    limit: int,
    corpus_version: str | None = None,
):
    return client.query_points(
        collection_name=collection_name,
        query=vector,
        query_filter=document_filter(document_sha, corpus_version),
        limit=limit,
        with_payload=True,
    ).points


"""
Indexation:
chunk → make_point_id → make_point → upsert_points → Qdrant

Avant indexation:
count_document_points → wach PDF deja kayn?

Recherche:
sou2al → embedding → search_points + document_filter → pages pertinentes

"""


if __name__ == "__main__":
    print(ensure_collections())
