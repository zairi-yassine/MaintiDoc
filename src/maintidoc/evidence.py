"""Je prépare les preuves montrées au technicien puis envoyées au VLM."""

from langchain_core.documents import Document


def build_evidence(pages, documents: list[Document], images, max_images=1, max_chars=8500):
    evidence, used_chars = [], 0
    for page_item in pages:
        page = page_item["page"]
        for document in documents:
            if document.metadata.get("page") != page or used_chars >= max_chars:
                continue
            excerpt = document.page_content[: min(2700, max_chars - used_chars)]
            if not excerpt:
                continue
            evidence.append(
                {
                    "id": document.metadata["evidence_id"],
                    "page": page,
                    "type": document.metadata["type"],
                    "content": excerpt,
                }
            )
            used_chars += len(excerpt)

    chosen_images = []
    for page_item in pages:
        page = page_item["page"]
        for image in images:
            if image["page"] == page and len(chosen_images) < max_images:
                chosen_images.append(image)
                evidence.append(
                    {
                        "id": image["id"],
                        "page": page,
                        "type": "image",
                        "content": f"Image originale (dimensions {image['width']}×{image['height']}).",
                    }
                )
    return evidence, chosen_images
