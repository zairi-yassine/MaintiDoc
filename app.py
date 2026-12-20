"""MaintiDoc — application Streamlit de RAG multimodal local (démonstration).

Je garde ici uniquement l'interface : configuration, import du PDF,
boutons et affichage. Le travail est fait par les modules de
src/maintidoc, chacun avec un rôle précis.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from maintidoc.evidence import build_context
from maintidoc.extraction import parse_pdf, sha256
from maintidoc.generation import call_vlm, validate_citations
from maintidoc.reranking import rerank_pages
from maintidoc.retrieval import (
    fuse_rrf,
    image_search,
    index_image_records,
    index_text_records,
    text_search,
)

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / 'data'
DATA_DIR.mkdir(exist_ok=True)
DEFAULT_PDF = APP_DIR / 'Manuel_Maintenance_SAN_Projet_Integrateur.pdf'

st.set_page_config(page_title='MaintiDoc | SAN', page_icon='🗂️', layout='wide')
st.title('MaintiDoc · Assistant documentaire SAN')
st.caption('Prototype pédagogique : extraction PDF, RAG texte + images, fusion RRF et génération locale via Ollama. Aucune action sur des équipements.')


with st.sidebar:
    st.header('Configuration')
    st.write('**PC Windows** — traitement séquentiel recommandé')
    model_name = st.text_input(
        'Modèle Ollama',
        'hf.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF:Q4_K_M',)
    ctx = st.select_slider('Contexte (tokens)', options=[2048, 4096, 8192], value=4096)
    max_images = st.slider('Images transmises au VLM', 0, 2, 1)
    top_pages = st.slider('Pages retenues après fusion', 1, 5, 3)
    st.caption('Embeddings calculés sur CPU pour limiter la pression mémoire sur le GPU.')
    if st.button('Tester Ollama'):
        try:
            from ollama import Client
            models = Client(host='http://127.0.0.1:11434').list()
            names = [m.model for m in models.models]
            if model_name in names:
                st.success('Modèle disponible localement')
            else:
                st.warning(f'Modèle non installé : {model_name}. Installer avec : ollama pull {model_name}')
        except Exception as ex:
            st.error(f'Ollama inaccessible : {ex}')

upload = st.file_uploader('Importer un manuel PDF', type=['pdf'])
if upload is not None:
    pdf_data, pdf_name = upload.getvalue(), upload.name
elif DEFAULT_PDF.exists():
    pdf_data, pdf_name = DEFAULT_PDF.read_bytes(), DEFAULT_PDF.name
    st.info(f'Manuel de démonstration chargé : {pdf_name}')
else:
    st.warning('Ajoutez un manuel PDF pour commencer.')
    st.stop()

pdf_hash = sha256(pdf_data)
texts, tables, images = parse_pdf(pdf_data, pdf_name)
with st.expander('Inventaire des éléments extraits', expanded=False):
    a,b,c = st.columns(3)
    a.metric('Pages avec texte', len(texts)); b.metric('Tableaux', len(tables)); c.metric('Images intégrées', len(images))
    st.dataframe(pd.DataFrame([{'page': x['page'], 'id': x['id'], 'type': x['type']} for x in [*texts,*tables,*images]]), hide_index=True)
    if images:
        img_sel = st.selectbox('Examiner une image extraite', list(range(len(images))), format_func=lambda i: f"{images[i]['id']} · page {images[i]['page']}")
        st.image(images[img_sel]['bytes'], caption=images[img_sel]['id'], width=650)

col1, col2 = st.columns([3,2])
with col1:
    question = st.text_area('Question du technicien', value='Que signifie le voyant orange sur le SAN-LAB 2000 ?', height=95)
with col2:
    visual_query = st.text_input('Recherche visuelle CLIP (anglais conseillé)', 'orange warning LED storage array front panel')
    st.caption('La recherche visuelle est facultative et distincte de la question en français.')

if st.button('Indexer et rechercher', type='primary'):
    if not question.strip():
        st.warning('Entrez une question.'); st.stop()
    try:
        text_index_records = [*texts, *tables]
        text_points, created = index_text_records(text_index_records, pdf_hash)
        st.caption(
            f"Qdrant texte : {text_points} points "
            f"({'indexés maintenant' if created else 'déjà présents, réutilisés'})"
        )
        t_hits = text_search(question, pdf_hash)
        if images:
            image_points, images_created = index_image_records(images, pdf_hash)
            st.caption(
                f"Qdrant images : {image_points} points "
                f"({'indexés maintenant' if images_created else 'déjà présents, réutilisés'})"
            )
            v_hits = image_search(visual_query, pdf_hash)
        else:
            v_hits = []
        candidates = fuse_rrf(t_hits, v_hits)[:8]
        try:
            merged = rerank_pages(question, candidates, texts, tables)[:top_pages]
            rerank_status = "Reranker appliqué après RRF."
        except Exception as rerank_error:
            merged = candidates[:top_pages]
            rerank_status = (
                "Reranker indisponible ; classement RRF conservé : "
                f"{type(rerank_error).__name__}: {rerank_error}"
            )
        evidence, selected_images = build_context(merged, texts, tables, images, max_images=max_images)
        st.session_state['search'] = {'hash':pdf_hash, 'question':question, 'merged':merged,
                                    'rerank_status':rerank_status,
                                    'evidence':evidence, 'images':selected_images}
    except Exception as ex:
        st.error(f'Erreur d’indexation / recherche : {type(ex).__name__}: {ex}')

state = st.session_state.get('search')
if state and state['hash'] == pdf_hash:
    st.subheader('Pages récupérées (RRF + reranker)')
    if state.get('rerank_status'):
        st.caption(state['rerank_status'])
    st.dataframe(pd.DataFrame(state['merged']), hide_index=True)
    with st.expander('Preuves retenues', expanded=True):
        for e in state['evidence']:
            st.markdown(f"**{e['id']} — page {e['page']} — {e['type']}**")
            if e['type'] != 'image':
                st.code(e['content'][:1100], language=None)
        for item in state['images']:
            st.image(item['bytes'], caption=f"{item['id']} · page {item['page']}", width=620)
    if st.button('Générer la réponse avec Qwen2.5-VL 7B'):
        try:
            with st.spinner('Inférence locale Ollama…'):
                raw = call_vlm(state['question'], state['evidence'], state['images'], model_name, ctx, 700)
            try:
                parsed = json.loads(raw)
                st.markdown('### Réponse')
                st.write(parsed.get('answer',''))
                st.caption(f"Statut : {parsed.get('status','inconnu')}")
                citations = validate_citations(parsed, state['evidence'])
                if citations:
                    st.markdown('**Références annoncées**')
                    for citation, ok in citations:
                        if ok:
                            st.success(f"{citation.get('id')} · page {citation.get('page')} — référence présente dans les preuves")
                        else:
                            st.error(f"Référence non vérifiable : {citation}")
                else:
                    st.warning('Aucune référence structurée fournie par le modèle.')
                for u in parsed.get('uncertainties', []):
                    st.warning(u)
                st.caption('Validation structurelle uniquement : la pertinence sémantique des citations doit être contrôlée humainement.')
            except json.JSONDecodeError:
                st.warning('Le modèle n’a pas renvoyé un JSON valide. Réponse brute :')
                st.code(raw)
            st.download_button('Télécharger la réponse brute JSON / texte', raw, 'maintidoc_reponse.txt')
        except Exception as ex:
            st.error(f'Erreur Ollama : {type(ex).__name__}: {ex}')

st.divider()
st.caption('Prototype didactique : sans authentification, sans MCP, sans ticket de maintenance. Pour production : permissions, stockage contrôlé, validation des preuves et protections complémentaires obligatoires.')
