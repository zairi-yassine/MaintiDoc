"""MaintiDoc — application Streamlit de RAG multimodal local (démonstration).

Je garde ici uniquement l'interface : configuration, import du PDF,
boutons et affichage. Le travail est fait par les modules de
src/maintidoc, chacun avec un rôle précis.
"""

import asyncio
import json
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from maintidoc.agent_service import resume_agent, run_agent
from maintidoc.documents import load_pdf_documents, sha256
from maintidoc.graph import build_answer_graph, build_search_graph
from maintidoc.vectorstores import index_image_records, index_text_documents

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / 'data'
DATA_DIR.mkdir(exist_ok=True)
DEFAULT_PDF = APP_DIR / 'Manuel_Maintenance_SAN_Projet_Integrateur.pdf'

st.set_page_config(page_title='MaintiDoc | SAN', page_icon='🗂️', layout='wide')
st.title('MaintiDoc · Assistant documentaire SAN')
st.caption('Prototype pédagogique : RAG LangChain, graphes LangGraph, agent Mistral et outils MCP simulés. Aucune action sur des équipements.')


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
documents, images = load_pdf_documents(pdf_data, pdf_name)
texts = [d for d in documents if d.metadata['type'] == 'texte']
tables = [d for d in documents if d.metadata['type'] == 'tableau']
with st.expander('Inventaire des éléments extraits', expanded=False):
    a,b,c = st.columns(3)
    a.metric('Pages avec texte', len(texts)); b.metric('Tableaux', len(tables)); c.metric('Images intégrées', len(images))
    st.dataframe(pd.DataFrame([{'page': d.metadata['page'], 'id': d.metadata['evidence_id'], 'type': d.metadata['type']} for d in documents] + [{'page': x['page'], 'id': x['id'], 'type': x['type']} for x in images]), hide_index=True)
    if images:
        img_sel = st.selectbox('Examiner une image extraite', list(range(len(images))), format_func=lambda i: f"{images[i]['id']} · page {images[i]['page']}")
        st.image(images[img_sel]['bytes'], caption=images[img_sel]['id'], width=650)

rag_tab, agent_tab = st.tabs(['RAG documentaire', 'Agent maintenance'])

with rag_tab:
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
            text_points, created = index_text_documents(documents, pdf_hash)
            st.caption(
                f"Qdrant texte LangChain : {text_points} points "
                f"({'indexés maintenant' if created else 'déjà présents, réutilisés'})"
            )
            if images:
                image_points, images_created = index_image_records(images, pdf_hash)
                st.caption(
                    f"Qdrant images LangChain : {image_points} points "
                    f"({'indexés maintenant' if images_created else 'déjà présents, réutilisés'})"
                )
            result = build_search_graph().invoke({
                'question': question,
                'visual_query': visual_query,
                'document_sha': pdf_hash,
                'documents': documents,
                'images': images,
                'top_pages': top_pages,
                'max_images': max_images,
            })
            st.session_state['search'] = {'hash':pdf_hash, 'question':question, 'merged':result['merged'],
                                        'rerank_status':result['rerank_status'],
                                        'evidence':result['evidence'], 'images':result['selected_images']}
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
                    answer_state = build_answer_graph().invoke({'question': state['question'], 'evidence': state['evidence'], 'images': state['images'], 'model': model_name, 'num_ctx': ctx, 'num_predict': 700})
                    raw = answer_state['raw']
                try:
                    parsed = answer_state['parsed']
                    if not answer_state['json_valid']:
                        raise json.JSONDecodeError('Réponse non conforme au schéma Pydantic', raw, 0)
                    st.markdown('### Réponse')
                    st.write(parsed.get('answer',''))
                    st.caption(f"Statut : {parsed.get('status','inconnu')}")
                    citations = answer_state['citations']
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

with agent_tab:
    st.subheader('Agent maintenance')
    st.caption('Mistral choisit les outils. Le RAG cherche dans le manuel, MCP donne l’historique et les tickets simulés.')
    equipment_id = st.text_input('Équipement', 'SAN-LAB-2000', key='agent_equipment')
    agent_question = st.text_area(
        'Demande à l’agent',
        value='Le voyant orange est allumé. Cherche dans le manuel, consulte l’historique et les tickets ouverts, puis prépare un ticket si nécessaire.',
        height=95,
        key='agent_question',
    )
    if st.button('Lancer l’agent', type='primary', key='run_agent'):
        if not equipment_id.strip() or not agent_question.strip():
            st.warning('Entrez un équipement et une demande.')
        else:
            try:
                with st.spinner('Indexation puis agent Mistral + MCP…'):
                    index_text_documents(documents, pdf_hash)
                    if images:
                        index_image_records(images, pdf_hash)
                    thread_id = f'maintidoc-{uuid.uuid4().hex[:8]}'
                    prompt = (
                        f'Équipement : {equipment_id.strip()}. {agent_question.strip()} '
                        'Appelle search_maintidoc, get_equipment_history, '
                        'get_open_tickets et create_ticket. Pour create_ticket, '
                        'mets approval_token à une chaîne vide.'
                    )
                    result, checkpointer = asyncio.run(
                        run_agent(prompt, documents, images, pdf_hash, thread_id)
                    )
                st.session_state['agent_run'] = {
                    'hash': pdf_hash,
                    'thread_id': thread_id,
                    'checkpointer': checkpointer,
                    'result': result,
                }
            except Exception as ex:
                st.error(f'Agent inaccessible : {type(ex).__name__}: {ex}')
                st.code('uv run python -m maintidoc.mcp_server', language='powershell')

    agent_run = st.session_state.get('agent_run')
    if agent_run and agent_run['hash'] == pdf_hash:
        result = agent_run['result']
        interrupts = result.get('__interrupt__') or []
        if interrupts:
            payload = interrupts[0].value
            st.warning('Approbation humaine requise avant création du ticket')
            st.write(f"**Équipement :** {payload.get('equipment_id', '')}")
            st.write(f"**Titre :** {payload.get('title', '')}")
            st.write(f"**Description :** {payload.get('description', '')}")
            approve_col, refuse_col = st.columns(2)
            decision = None
            if approve_col.button('Approuver', type='primary', key='approve_ticket'):
                decision = True
            if refuse_col.button('Refuser', key='refuse_ticket'):
                decision = False
            if decision is not None:
                try:
                    with st.spinner('Reprise du graphe agent…'):
                        result = asyncio.run(
                            resume_agent(
                                decision,
                                documents,
                                images,
                                pdf_hash,
                                agent_run['thread_id'],
                                agent_run['checkpointer'],
                            )
                        )
                    agent_run['result'] = result
                    st.session_state['agent_run'] = agent_run
                    st.rerun()
                except Exception as ex:
                    st.error(f'Reprise impossible : {type(ex).__name__}: {ex}')
                    st.code('uv run python -m maintidoc.mcp_server', language='powershell')
        else:
            messages = result.get('messages', [])
            final_messages = [
                message for message in messages
                if type(message).__name__ == 'AIMessage' and str(message.content).strip()
            ]
            if final_messages:
                st.markdown('### Résultat de l’agent')
                st.write(final_messages[-1].content)
            with st.expander('Détails des outils', expanded=False):
                for message in messages:
                    if type(message).__name__ == 'ToolMessage':
                        st.markdown(f"**{getattr(message, 'name', 'outil')}**")
                        st.code(str(message.content), language='json')

st.divider()
st.caption('Prototype didactique : données MCP simulées, sans authentification. Pour production : permissions, stockage contrôlé, validation des preuves et protections complémentaires obligatoires.')
