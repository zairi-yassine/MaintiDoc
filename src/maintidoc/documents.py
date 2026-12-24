"""Je transforme le PDF en documents LangChain.

LangChain transporte les preuves avec Document. Je garde ici les règles
du projet : IDs de citation, pages, tableaux, images et exclusion de la
banque de questions.
"""

import hashlib
import io

import pymupdf
import streamlit as st
from langchain_core.documents import Document
from PIL import Image

from maintidoc.config import QUESTION_BANK_HEADER, QUESTION_BANK_HEADING


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _without_question_bank(text: str) -> str:
    return text.split(QUESTION_BANK_HEADING, 1)[0].strip()


def _is_question_bank_table(rows) -> bool:
    if not rows:
        return False
    header = [str(cell or "").strip().lower() for cell in rows[0]]
    return header == QUESTION_BANK_HEADER


@st.cache_data(show_spinner="Extraction du PDF en cours…")
def load_pdf_documents(data: bytes, source: str):
    """Je rends les preuves texte/tableau en Document et les images à part."""
    pdf = pymupdf.open(stream=data, filetype="pdf")
    digest = sha256(data)[:12]
    documents, images = [], []

    for page_index, page in enumerate(pdf):
        page_number = page_index + 1
        text = _without_question_bank(page.get_text("text", sort=True).strip())
        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "evidence_id": f"P{page_number:02d}-TEXT",
                        "page": page_number,
                        "type": "texte",
                        "document": source,
                        "document_sha": digest,
                    },
                )
            )

        try:
            for table_index, table in enumerate(page.find_tables().tables, 1):
                rows = [
                    [str(value or "").strip() for value in row]
                    for row in table.extract()
                ]
                if _is_question_bank_table(rows):
                    continue
                documents.append(
                    Document(
                        page_content="\n".join(" | ".join(row) for row in rows),
                        metadata={
                            "evidence_id": f"P{page_number:02d}-TAB{table_index:02d}",
                            "page": page_number,
                            "type": "tableau",
                            "document": source,
                            "document_sha": digest,
                        },
                    )
                )
        except Exception:
            pass

        seen = set()
        for image_index, info in enumerate(page.get_images(full=True), 1):
            xref = info[0]
            if xref in seen:
                continue
            seen.add(xref)
            try:
                extracted = pdf.extract_image(xref)
                image = Image.open(io.BytesIO(extracted["image"])).convert("RGB")
                if image.width < 120 or image.height < 85:
                    continue
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                images.append(
                    {
                        "id": f"P{page_number:02d}-IMG{image_index:02d}",
                        "page": page_number,
                        "type": "image",
                        "bytes": buffer.getvalue(),
                        "width": image.width,
                        "height": image.height,
                        "document": source,
                        "document_sha": digest,
                    }
                )
            except Exception:
                continue

    pdf.close()
    return documents, images
