"""Paramètres communs à tous les composants du projet.

Fournisseur des modèles (variable FOURNISSEUR) :
- "ollama" (défaut) : modèles locaux, aucune clé API.
      ollama pull qwen3-vl:4b-instruct   (LLM multimodal : vision + appels d'outils)
      ollama pull nomic-embed-text       (embeddings)
- "openai" : nécessite OPENAI_API_KEY.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

RACINE = Path(__file__).resolve().parent
DOSSIER_DATA = RACINE / "data"
DOSSIER_MANUELS = DOSSIER_DATA / "manuels"
DOSSIER_PHOTOS = DOSSIER_DATA / "photos"
DOSSIER_FIGURES = DOSSIER_DATA / "figures"
REGISTRE_GARANTIE = DOSSIER_DATA / "registre_garantie.db"

COLLECTION_PASSAGES = "manuels_passages"
COLLECTION_FIGURES = "manuels_figures"

FOURNISSEUR = os.getenv("FOURNISSEUR", "ollama").lower()
MODELES_PAR_DEFAUT = {
    "ollama": {"llm": "qwen3-vl:4b-instruct", "embeddings": "nomic-embed-text"},
    "openai": {"llm": "gpt-4.1-mini", "embeddings": "text-embedding-3-small"},
}
if FOURNISSEUR not in MODELES_PAR_DEFAUT:
    raise ValueError(f"FOURNISSEUR doit valoir 'ollama' ou 'openai' (reçu : {FOURNISSEUR!r})")

MODELE_LLM = os.getenv("MODELE_LLM", MODELES_PAR_DEFAUT[FOURNISSEUR]["llm"])  # multimodal (texte + image)
MODELE_EMBEDDINGS = os.getenv("MODELE_EMBEDDINGS", MODELES_PAR_DEFAUT[FOURNISSEUR]["embeddings"])
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

# Les vecteurs dépendent du modèle d'embeddings : une base par fournisseur
DOSSIER_CHROMA = DOSSIER_DATA / f"chroma_db_{FOURNISSEUR}"

MCP_HOTE = os.getenv("MCP_HOTE", "0.0.0.0")
MCP_PORT = int(os.getenv("MCP_PORT", "24000"))
MCP_URL = os.getenv("MCP_URL", f"http://localhost:{MCP_PORT}/mcp")


def creer_llm():
    """LLM multimodal (vision + appels d'outils) du fournisseur choisi."""
    if FOURNISSEUR == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=MODELE_LLM, base_url=OLLAMA_URL, temperature=0, num_ctx=16384)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=MODELE_LLM, temperature=0)


def creer_embeddings():
    if FOURNISSEUR == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=MODELE_EMBEDDINGS, base_url=OLLAMA_URL)
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=MODELE_EMBEDDINGS)
