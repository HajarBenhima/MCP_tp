"""Agent RAG multimodal (exécuté côté serveur MCP, derrière l'outil rag_multimodal).

        START
          │
   analyser_photo   (LLM vision : décrit la photo d'écran du client, si fournie)
          │
     rechercher     (ChromaDB : passages de texte + figures des manuels)
          │
       generer      (LLM multimodal : question + photo + passages + figures ─► réponse sourcée)
          │
         END
"""

import base64
import re
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from config import (
    COLLECTION_FIGURES,
    COLLECTION_PASSAGES,
    DOSSIER_CHROMA,
    DOSSIER_PHOTOS,
    creer_embeddings,
    creer_llm,
)

NB_PASSAGES = 4
NB_FIGURES = 3
EXTENSIONS_PHOTO = (".png", ".jpg", ".jpeg", ".webp")


class EtatRAG(TypedDict, total=False):
    question: str
    image_ref: str | None
    photo: Path | None
    description_photo: str
    passages: list[Document]
    figures: list[Document]
    reponse: str


# --------------------------------------------------------------------------
# Ressources (chargées à la première utilisation)
# --------------------------------------------------------------------------
@lru_cache
def llm():
    return creer_llm()


@lru_cache
def base_vectorielle(collection: str) -> Chroma:
    if not DOSSIER_CHROMA.exists():
        raise RuntimeError("Base ChromaDB absente : lancez d'abord `uv run indexation.py`.")
    return Chroma(
        collection_name=collection,
        embedding_function=creer_embeddings(),
        persist_directory=str(DOSSIER_CHROMA),
    )


def resoudre_photo(image_ref: str | None) -> Path | None:
    """Associe une référence (ex. img_px200_01) au fichier image stocké côté serveur."""
    if not image_ref:
        return None
    if not re.fullmatch(r"[\w\-]+", image_ref):
        raise ValueError(f"Référence d'image invalide : {image_ref!r}")
    for extension in EXTENSIONS_PHOTO:
        chemin = DOSSIER_PHOTOS / f"{image_ref}{extension}"
        if chemin.exists():
            return chemin
    raise FileNotFoundError(f"Aucune photo trouvée pour la référence {image_ref!r}")


def bloc_image(chemin: Path) -> dict:
    mime = "image/jpeg" if chemin.suffix.lower() in (".jpg", ".jpeg") else f"image/{chemin.suffix[1:].lower()}"
    donnees = base64.b64encode(chemin.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{donnees}"}}


# --------------------------------------------------------------------------
# Nœuds
# --------------------------------------------------------------------------
def analyser_photo(etat: EtatRAG) -> EtatRAG:
    photo = resoudre_photo(etat.get("image_ref"))
    if photo is None:
        return {"photo": None, "description_photo": ""}
    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": (
                    "Voici la photo de l'écran d'un appareil envoyée par un client. Décris "
                    "objectivement en français le modèle visible, les pictogrammes affichés "
                    "(forme, couleur, symboles), les voyants allumés et tout texte lisible. "
                    "N'interprète pas leur signification."
                ),
            },
            bloc_image(photo),
        ]
    )
    return {"photo": photo, "description_photo": llm().invoke([message]).content}


def rechercher(etat: EtatRAG) -> EtatRAG:
    requete = f"{etat['question']}\n{etat.get('description_photo', '')}".strip()
    passages = base_vectorielle(COLLECTION_PASSAGES).similarity_search(requete, k=NB_PASSAGES)
    figures = base_vectorielle(COLLECTION_FIGURES).similarity_search(requete, k=NB_FIGURES)
    return {"passages": passages, "figures": figures}


CONSIGNES = """Tu es l'assistant technique du service après-vente d'un distributeur d'appareils électroniques.
Réponds en français, au format Markdown, UNIQUEMENT à partir des passages et des figures des manuels fournis.
- Compare la photo du client (si fournie) aux figures des manuels pour identifier le pictogramme.
- Cite tes sources dans le texte avec leurs identifiants entre crochets, ex. [P1] ou [F2].
- Termine par une section « Sources » listant chaque source utilisée : identifiant, manuel, page, figure.
- Si les manuels ne permettent pas de répondre, dis-le clairement sans inventer."""


def generer(etat: EtatRAG) -> EtatRAG:
    contenu: list[dict] = [{"type": "text", "text": f"Question du client : {etat['question']}"}]

    if etat.get("photo"):
        contenu.append({"type": "text", "text": f"Photo jointe par le client (référence {etat['image_ref']}) :"})
        contenu.append(bloc_image(etat["photo"]))
        contenu.append({"type": "text", "text": f"Description de la photo : {etat['description_photo']}"})

    contenu.append({"type": "text", "text": "Passages extraits des manuels :"})
    for i, doc in enumerate(etat["passages"], start=1):
        m = doc.metadata
        contenu.append({"type": "text", "text": f"[P{i}] ({m['manuel']}, {m['source']}, page {m['page']})\n{doc.page_content}"})

    contenu.append({"type": "text", "text": "Figures extraites des manuels :"})
    for i, doc in enumerate(etat["figures"], start=1):
        m = doc.metadata
        contenu.append({"type": "text", "text": f"[F{i}] ({m['manuel']}, {m['source']}, page {m['page']}) — {m['legende']}"})
        chemin = Path(m["chemin_image"])
        if chemin.exists():
            contenu.append(bloc_image(chemin))

    reponse = llm().invoke([SystemMessage(CONSIGNES), HumanMessage(content=contenu)])
    return {"reponse": reponse.content}


def construire_agent_rag():
    graphe = StateGraph(EtatRAG)
    graphe.add_node("analyser_photo", analyser_photo)
    graphe.add_node("rechercher", rechercher)
    graphe.add_node("generer", generer)
    graphe.add_edge(START, "analyser_photo")
    graphe.add_edge("analyser_photo", "rechercher")
    graphe.add_edge("rechercher", "generer")
    graphe.add_edge("generer", END)
    return graphe.compile()


agent_rag = construire_agent_rag()


def repondre(question: str, image_ref: str | None = None) -> str:
    return agent_rag.invoke({"question": question, "image_ref": image_ref})["reponse"]
