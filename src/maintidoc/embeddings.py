"""Je charge les deux modèles d'embedding du RAG.

BGE-M3 sert au texte. CLIP sert aux images et à la requête visuelle.
Je ne mélange jamais leurs vecteurs : ce sont deux espaces différents.
"""

import io

import numpy as np
import streamlit as st
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from PIL import Image


@st.cache_resource(show_spinner="Chargement de BGE-M3…")
def get_text_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


class ClipEmbeddings(Embeddings):
    """Je donne à CLIP l'interface Embeddings attendue par LangChain."""

    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            "sentence-transformers/clip-ViT-B-32", device="cpu"
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def embed_images(self, image_bytes: list[bytes]) -> list[list[float]]:
        images = [Image.open(io.BytesIO(data)).convert("RGB") for data in image_bytes]
        vectors = self.model.encode(
            images, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32).tolist()


@st.cache_resource(show_spinner="Chargement de CLIP…")
def get_clip_embeddings() -> ClipEmbeddings:
    return ClipEmbeddings()
