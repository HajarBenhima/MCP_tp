"""Tests hors-ligne (aucun appel au LLM ni au serveur MCP).

Usage : uv run python -m unittest discover tests -v
"""

import asyncio
import sqlite3
from contextlib import closing
import sys
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402

import generer_donnees  # noqa: E402
from config import DOSSIER_MANUELS, REGISTRE_GARANTIE  # noqa: E402
from graph import Classification, construire_graphe  # noqa: E402
from outils_garantie import ajouter_mois, connexion_lecture_seule, verifier_garantie  # noqa: E402


def setUpModule():
    if not REGISTRE_GARANTIE.exists() or not list(DOSSIER_MANUELS.glob("*.pdf")):
        generer_donnees.generer_manuels()
        generer_donnees.generer_photo_ecran()
        generer_donnees.generer_registre()


class TestGarantie(unittest.TestCase):
    def test_exemple_2_sous_garantie(self):
        r = verifier_garantie("PX200-0042", aujourd_hui=date(2026, 11, 28))
        self.assertTrue(r["trouve"])
        self.assertEqual(r["modele"], "PX-200")
        self.assertEqual(r["date_fin_garantie"], "2027-06-12")
        self.assertTrue(r["sous_garantie"])

    def test_garantie_expiree(self):
        r = verifier_garantie("px200-0017", aujourd_hui=date(2026, 11, 28))
        self.assertFalse(r["sous_garantie"])
        self.assertEqual(r["jours_restants"], 0)

    def test_numero_inconnu_ou_invalide(self):
        self.assertFalse(verifier_garantie("PX200-9999")["trouve"])
        self.assertFalse(verifier_garantie("'; DROP TABLE garanties; --")["trouve"])

    def test_registre_en_lecture_seule(self):
        with closing(connexion_lecture_seule()) as cnx, self.assertRaises(sqlite3.OperationalError):
            cnx.execute("DELETE FROM garanties")

    def test_ajouter_mois_fin_de_mois(self):
        self.assertEqual(ajouter_mois(date(2024, 1, 31), 1), date(2024, 2, 29))


class TestIndexation(unittest.TestCase):
    def test_extraction_passages_et_figures(self):
        from indexation import extraire

        passages, figures = extraire(avec_vision=False)
        self.assertTrue(passages)
        legendes = [f.metadata["legende"] for f in figures]
        self.assertEqual(len(figures), 7)
        self.assertTrue(any("goutte d'encre" in l and "Figure 3.1" in l for l in legendes))
        for f in figures:
            self.assertTrue(Path(f.metadata["chemin_image"]).exists())


class TestPhoto(unittest.TestCase):
    def test_resolution_reference_photo(self):
        from agent_rag import resoudre_photo

        self.assertTrue(resoudre_photo("img_px200_01").exists())
        self.assertIsNone(resoudre_photo(None))
        with self.assertRaises(ValueError):
            resoudre_photo("../../etc/passwd")
        with self.assertRaises(FileNotFoundError):
            resoudre_photo("img_inconnue")


# --------------------------------------------------------------------------
# Routage du graphe avec un LLM simulé
# --------------------------------------------------------------------------
class FauxLLM:
    """Simule le classifieur et les agents : 1er tour = appel d'outil, 2e tour = réponse finale."""

    def __init__(self):
        self.appels_outils = []

    def with_structured_output(self, _schema):
        class Classifieur:
            async def ainvoke(self, messages):
                texte = messages[-1].content.lower()
                if "garantie" in texte:
                    return Classification(categorie="garantie", numero_serie="PX200-0042", justification="garantie")
                return Classification(categorie="documentation", image_ref="img_px200_01", justification="dépannage")

        return Classifieur()

    def bind_tools(self, outils):
        parent = self
        nom_outil = outils[0].name

        class Agent:
            async def ainvoke(self, messages):
                if messages[-1].type == "tool":
                    return AIMessage(content=f"Réponse finale basée sur : {messages[-1].content}")
                args = {"numero_serie": "PX200-0042"} if nom_outil == "consulter_garantie" else {
                    "question": messages[-1].content, "image_ref": "img_px200_01"}
                parent.appels_outils.append(nom_outil)
                return AIMessage(content="", tool_calls=[{"name": nom_outil, "args": args, "id": "appel_1"}])

        return Agent()


@tool
def rag_multimodal(question: str, image_ref: str | None = None) -> str:
    """Faux outil MCP."""
    return f"Figure 3.1 : niveau d'encre bas [F1] (photo {image_ref})"


class TestGraphe(unittest.TestCase):
    def executer(self, demande):
        faux = FauxLLM()
        graphe = construire_graphe([rag_multimodal], llm=faux)
        etat = asyncio.run(graphe.ainvoke({"messages": [HumanMessage(demande)], "reponse_finale": None}))
        return etat, faux

    def test_exemple_1_documentation(self):
        etat, faux = self.executer("Mon imprimante PX-200 affiche un voyant clignotant. Photo img_px200_01.")
        self.assertEqual(etat["categorie"], "documentation")
        self.assertEqual(etat["agent"], "agent_documentaire")
        self.assertEqual(faux.appels_outils, ["rag_multimodal"])
        self.assertIn("Figure 3.1", etat["reponse_finale"])

    def test_exemple_2_garantie(self):
        etat, faux = self.executer("Est-ce que mon imprimante est encore sous garantie ? PX200-0042")
        self.assertEqual(etat["categorie"], "garantie")
        self.assertEqual(etat["agent"], "agent_garantie")
        self.assertEqual(faux.appels_outils, ["consulter_garantie"])
        self.assertIn("2027-06-12", etat["reponse_finale"])


if __name__ == "__main__":
    unittest.main()
