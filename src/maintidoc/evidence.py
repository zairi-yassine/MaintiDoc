"""Construction du paquet de preuves.

Je rassemble les extraits et les images des pages retenues, avec leurs
identifiants et leurs pages, avant l'appel au modèle de génération.
"""


def build_context(pages, text_records, table_records, image_records, max_images=1, max_chars=8500):
    page_ids = [p['page'] for p in pages]
    evidence = []
    used_chars = 0
    for p in page_ids:
        for d in [*text_records, *table_records]:
            if d['page'] != p or used_chars >= max_chars:
                continue
            excerpt = d['text'][:min(2700, max_chars-used_chars)]
            if not excerpt:
                continue
            evidence.append({'id': d['id'], 'page': p, 'type': d['type'], 'content': excerpt})
            used_chars += len(excerpt)
    chosen_images = []
    for p in page_ids:
        for d in image_records:
            if d['page'] == p and len(chosen_images) < max_images:
                chosen_images.append(d)
                evidence.append({'id': d['id'], 'page': p, 'type': 'image',
                                 'content': f'Image originale (dimensions {d["width"]}×{d["height"]}).'})
    return evidence, chosen_images
