"""Constantes partagées du corpus MaintiDoc.

Je mets ici les valeurs utilisées par plusieurs modules, pour éviter
les imports circulaires entre extraction, indexation et recherche.
"""

# Je retire la banque de questions du corpus indexé : elle sert à évaluer
# le système, elle ne doit jamais devenir une preuve pour répondre.
QUESTION_BANK_HEADING = "7. Jeu de questions pour le RAG multimodal"
QUESTION_BANK_HEADER = ["id", "question", "source attendue"]

# Je versionne le corpus pour exclure les anciens points Qdrant qui
# contenaient encore la banque de questions.
TEXT_CORPUS_VERSION = "no-question-bank-v1"
