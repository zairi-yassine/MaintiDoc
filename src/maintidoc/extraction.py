"""Extraction du manuel PDF.

Je transforme le PDF en enregistrements texte, tableaux et images,
avec l'identifiant et la page qui serviront ensuite de citations.
"""

import hashlib
import io

import pymupdf
import streamlit as st
from PIL import Image

from maintidoc.config import QUESTION_BANK_HEADER, QUESTION_BANK_HEADING


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def remove_question_bank_section(text: str) -> str:
    return text.split(QUESTION_BANK_HEADING, 1)[0].strip()


def is_question_bank_table(rows) -> bool:
    if not rows:
        return False
    header = [str(cell or "").strip().lower() for cell in rows[0]]
    return header == QUESTION_BANK_HEADER


@st.cache_data(show_spinner='Extraction du PDF en cours…')
def parse_pdf(data: bytes, source: str):
    doc = pymupdf.open(stream=data, filetype='pdf')
    digest = sha256(data)[:12]
    texts, tables, images = [], [], []
    for page_index, page in enumerate(doc):
        p = page_index + 1
        text = remove_question_bank_section(
    page.get_text('text', sort=True).strip())
        if text:
            texts.append({'id': f'P{p:02d}-TEXT', 'page': p, 'type': 'texte', 'text': text,
                          'document': source, 'sha': digest})
        try:
            found = page.find_tables()
            for j, table in enumerate(found.tables, 1):
                rows = table.extract()
                clean = [[str(v or '').strip() for v in row] for row in rows]
                if is_question_bank_table(clean):
                    continue
                record = {'id': f'P{p:02d}-TAB{j:02d}', 'page': p, 'type': 'tableau',
                          'text': '\n'.join(' | '.join(r) for r in clean), 'rows': clean,
                          'document': source, 'sha': digest}
                tables.append(record)
        except Exception:
            pass  # Certains PDF ne se prêtent pas au détecteur de tableaux.
        seen = set()
        for j, info in enumerate(page.get_images(full=True), 1):
            xref = info[0]
            if xref in seen:
                continue
            seen.add(xref)
            try:
                item = doc.extract_image(xref)
                im = Image.open(io.BytesIO(item['image'])).convert('RGB')
                if im.width < 120 or im.height < 85:
                    continue
                buffer = io.BytesIO()
                im.save(buffer, format='PNG')
                img_bytes = buffer.getvalue()
                images.append({'id': f'P{p:02d}-IMG{j:02d}', 'page': p, 'type': 'image',
                               'bytes': img_bytes, 'width': im.width, 'height': im.height,
                               'document': source, 'sha': digest})
            except Exception:
                continue
    doc.close()
    return texts, tables, images
