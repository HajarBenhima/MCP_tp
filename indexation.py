"""Indexation multimodale des manuels PDF dans ChromaDB.

PDF ──► Texte  ──► passages ─────────────────────────────► Embeddings ─► ChromaDB (manuels_passages)
    └─► Images ──► figures (PNG) + légende + description ─► Embeddings ─► ChromaDB (manuels_figures)

Chaque figure est décrite par le LLM multimodal (vision) ; la description est concaténée à la
légende extraite du PDF, puis vectorisée. Le chemin de l'image est conservé en métadonnée pour
que l'agent RAG puisse renvoyer la figure elle-même au LLM lors de la génération.

Usage : uv run indexation.py [--sans-vision]
"""

import argparse
import base64
import shutil
from pathlib import Path

import pymupdf as fitz
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from config import (
    COLLECTION_FIGURES,
    COLLECTION_PASSAGES,
    DOSSIER_CHROMA,
    DOSSIER_FIGURES,
    DOSSIER_MANUELS,
    creer_embeddings,
    creer_llm,
)

TAILLE_MAX_PASSAGE = 700


def image_en_data_url(chemin: Path) -> str:
    donnees = base64.b64encode(chemin.read_bytes()).decode()
    return f"data:image/png;base64,{donnees}"


def decouper_en_passages(texte: str) -> list[str]:
    """Découpe le texte d'une page en paragraphes regroupés (≈ TAILLE_MAX_PASSAGE caractères)."""
    paragraphes = [p.strip().replace("\n", " ") for p in texte.split("\n\n") if p.strip()]
    passages, courant = [], ""
    for paragraphe in paragraphes:
        if courant and len(courant) + len(paragraphe) > TAILLE_MAX_PASSAGE:
            passages.append(courant)
            courant = paragraphe
        else:
            courant = f"{courant}\n{paragraphe}".strip()
    if courant:
        passages.append(courant)
    return passages


def legende_de_figure(page: fitz.Page, zone_image: fitz.Rect) -> str:
    """Récupère le texte placé à côté ou juste sous l'image (sa légende)."""
    morceaux = []
    for x0, y0, x1, y1, texte, *_ in page.get_text("blocks"):
        bloc = fitz.Rect(x0, y0, x1, y1)
        a_droite = bloc.x0 >= zone_image.x1 - 5 and bloc.y0 < zone_image.y1 and bloc.y1 > zone_image.y0
        dessous = 0 <= bloc.y0 - zone_image.y1 < 30 and bloc.x0 < zone_image.x1
        if a_droite or dessous:
            morceaux.append(texte.strip().replace("\n", " "))
    return " ".join(morceaux)


def decrire_figure(llm, chemin: Path, legende: str) -> str:
    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": (
                    "Tu indexes les figures d'un manuel technique. Décris précisément et en français "
                    "ce que montre cette image (forme, couleur, symboles) en 2 ou 3 phrases, pour "
                    f"permettre de la retrouver par recherche sémantique. Légende du manuel : {legende}"
                ),
            },
            {"type": "image_url", "image_url": {"url": image_en_data_url(chemin)}},
        ]
    )
    return llm.invoke([message]).content


def extraire(avec_vision: bool) -> tuple[list[Document], list[Document]]:
    llm = creer_llm() if avec_vision else None
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
    passages, figures = [], []

    for pdf in sorted(DOSSIER_MANUELS.glob("*.pdf")):
        doc = fitz.open(pdf)
        titre_manuel = doc[0].get_text().splitlines()[0].strip()
        for num_page, page in enumerate(doc, start=1):
            # ---- Texte ------------------------------------------------------------
            for i, passage in enumerate(decouper_en_passages(page.get_text())):
                passages.append(
                    Document(
                        page_content=passage,
                        metadata={
                            "source": pdf.name,
                            "manuel": titre_manuel,
                            "page": num_page,
                            "id": f"{pdf.stem}_p{num_page}_t{i + 1}",
                        },
                    )
                )
            # ---- Images -----------------------------------------------------------
            for i, info in enumerate(page.get_images(full=True), start=1):
                xref = info[0]
                zones = page.get_image_rects(xref)
                legende = legende_de_figure(page, zones[0]) if zones else ""
                pixmap = fitz.Pixmap(doc, xref)
                if pixmap.n - pixmap.alpha >= 4:  # CMYK -> RGB
                    pixmap = fitz.Pixmap(fitz.csRGB, pixmap)
                id_figure = f"{pdf.stem}_p{num_page}_f{i}"
                chemin = DOSSIER_FIGURES / f"{id_figure}.png"
                pixmap.save(chemin)

                description = decrire_figure(llm, chemin, legende) if llm else ""
                figures.append(
                    Document(
                        page_content=f"{legende}\n{description}".strip(),
                        metadata={
                            "source": pdf.name,
                            "manuel": titre_manuel,
                            "page": num_page,
                            "id": id_figure,
                            "legende": legende,
                            "chemin_image": str(chemin),
                        },
                    )
                )
                print(f"  figure {id_figure} : {legende[:70]}…")
        doc.close()
    return passages, figures


def indexer(avec_vision: bool = True):
    print(f"Lecture des manuels dans {DOSSIER_MANUELS}")
    passages, figures = extraire(avec_vision)

    shutil.rmtree(DOSSIER_CHROMA, ignore_errors=True)  # ré-indexation complète
    embeddings = creer_embeddings()
    for nom, docs in ((COLLECTION_PASSAGES, passages), (COLLECTION_FIGURES, figures)):
        Chroma.from_documents(
            documents=docs,
            embedding=embeddings,
            ids=[d.metadata["id"] for d in docs],
            collection_name=nom,
            persist_directory=str(DOSSIER_CHROMA),
        )
        print(f"Collection {nom} : {len(docs)} éléments indexés")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--sans-vision",
        action="store_true",
        help="n'utilise que la légende du PDF pour décrire les figures (pas d'appel au LLM vision)",
    )
    indexer(avec_vision=not parser.parse_args().sans_vision)
