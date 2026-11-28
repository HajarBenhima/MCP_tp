"""Outil local de l'agent garantie : consultation du registre (lecture seule)."""

import re
import sqlite3
from contextlib import closing
from calendar import monthrange
from datetime import date

from langchain_core.tools import tool

from config import REGISTRE_GARANTIE


def ajouter_mois(depart: date, mois: int) -> date:
    annee, mois_index = divmod(depart.month - 1 + mois, 12)
    annee += depart.year
    mois_cible = mois_index + 1
    return date(annee, mois_cible, min(depart.day, monthrange(annee, mois_cible)[1]))


def connexion_lecture_seule() -> sqlite3.Connection:
    """Ouvre le registre en mode `ro` : toute tentative d'écriture lève une erreur SQLite."""
    if not REGISTRE_GARANTIE.exists():
        raise FileNotFoundError("Registre absent : lancez d'abord `uv run generer_donnees.py`.")
    cnx = sqlite3.connect(f"file:{REGISTRE_GARANTIE}?mode=ro", uri=True)
    cnx.row_factory = sqlite3.Row
    return cnx


def verifier_garantie(numero_serie: str, aujourd_hui: date | None = None) -> dict:
    aujourd_hui = aujourd_hui or date.today()
    numero = numero_serie.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]+-\d{4}", numero):
        return {"numero_serie": numero_serie, "trouve": False, "message": "Format de numéro de série invalide (attendu : MODELE-XXXX)."}

    with closing(connexion_lecture_seule()) as cnx:
        ligne = cnx.execute(
            "SELECT numero_serie, modele, date_achat, duree_mois FROM garanties WHERE numero_serie = ?",
            (numero,),
        ).fetchone()
    if ligne is None:
        return {"numero_serie": numero, "trouve": False, "message": "Numéro de série inconnu du registre."}

    date_achat = date.fromisoformat(ligne["date_achat"])
    fin = ajouter_mois(date_achat, ligne["duree_mois"])
    sous_garantie = aujourd_hui <= fin
    return {
        "numero_serie": ligne["numero_serie"],
        "trouve": True,
        "modele": ligne["modele"],
        "date_achat": date_achat.isoformat(),
        "duree_garantie_mois": ligne["duree_mois"],
        "date_fin_garantie": fin.isoformat(),
        "date_verification": aujourd_hui.isoformat(),
        "sous_garantie": sous_garantie,
        "jours_restants": (fin - aujourd_hui).days if sous_garantie else 0,
    }


@tool
def consulter_garantie(numero_serie: str) -> dict:
    """Consulte le registre des garanties (lecture seule) pour un numéro de série.

    Args:
        numero_serie: numéro de série de l'appareil, ex. "PX200-0042".

    Returns:
        Le modèle, la date d'achat, la date de fin de garantie et le statut (sous_garantie).
    """
    return verifier_garantie(numero_serie)
