"""Génère les données de démonstration du service après-vente.

- data/manuels/*.pdf      : manuels constructeur (texte + figures de pictogrammes)
- data/photos/*.png       : photos d'écran envoyées par les clients (ex. img_px200_01)
- data/registre_garantie.db : registre des garanties (SQLite)

Usage : uv run generer_donnees.py
"""

import io
import sqlite3
from contextlib import closing
from pathlib import Path

import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont

from config import DOSSIER_MANUELS, DOSSIER_PHOTOS, REGISTRE_GARANTIE

ORANGE = (240, 140, 20)
ROUGE = (210, 40, 40)
BLEU = (30, 110, 200)
VERT = (40, 160, 70)
GRIS = (60, 60, 60)


# --------------------------------------------------------------------------
# Pictogrammes (dessinés avec Pillow)
# --------------------------------------------------------------------------
def _toile(taille=220):
    img = Image.new("RGB", (taille, taille), "white")
    return img, ImageDraw.Draw(img)


def picto_goutte_encre(couleur=ORANGE):
    img, d = _toile()
    d.ellipse((60, 90, 160, 190), fill=couleur)
    d.polygon([(110, 25), (62, 125), (158, 125)], fill=couleur)
    d.text((98, 120), "!", fill="white", font=_police(48))
    return img


def picto_bourrage_papier(couleur=ROUGE):
    img, d = _toile()
    d.rectangle((55, 30, 165, 190), outline=GRIS, width=8)
    for y in (65, 95, 125):
        d.line((75, y, 145, y), fill=GRIS, width=5)
    d.line((40, 100, 180, 200), fill=couleur, width=14)
    d.line((180, 100, 40, 200), fill=couleur, width=14)
    return img


def picto_erreur_generale(couleur=ROUGE):
    img, d = _toile()
    d.polygon([(110, 20), (20, 190), (200, 190)], outline=couleur, width=10)
    d.text((95, 70), "!", fill=couleur, font=_police(100))
    return img


def picto_wifi(couleur=BLEU):
    img, d = _toile()
    for r, w in ((90, 12), (62, 12), (34, 12)):
        d.arc((110 - r, 150 - r, 110 + r, 150 + r), 220, 320, fill=couleur, width=w)
    d.ellipse((98, 140, 122, 164), fill=couleur)
    return img


def picto_tambour(couleur=ORANGE):
    img, d = _toile()
    d.ellipse((30, 70, 190, 150), outline=GRIS, width=8)
    d.ellipse((90, 95, 130, 125), fill=couleur)
    d.text((150, 20), "!", fill=couleur, font=_police(70))
    return img


def picto_mise_a_jour(couleur=VERT):
    img, d = _toile()
    d.arc((40, 40, 180, 180), 30, 330, fill=couleur, width=14)
    d.polygon([(160, 40), (195, 85), (140, 90)], fill=couleur)
    return img


def picto_surchauffe(couleur=ROUGE):
    img, d = _toile()
    d.rectangle((95, 25, 125, 150), outline=couleur, width=8)
    d.ellipse((75, 130, 145, 200), fill=couleur)
    d.rectangle((103, 80, 117, 150), fill=couleur)
    return img


def _police(taille):
    for chemin in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ):
        if Path(chemin).exists():
            return ImageFont.truetype(chemin, taille)
    return ImageFont.load_default(size=taille)


def _png(img: Image.Image) -> bytes:
    tampon = io.BytesIO()
    img.save(tampon, format="PNG")
    return tampon.getvalue()


# --------------------------------------------------------------------------
# Contenu des manuels
# --------------------------------------------------------------------------
MANUELS = {
    "manuel_px200.pdf": {
        "titre": "Imprimante PX-200 — Manuel d'utilisation et de dépannage",
        "pages": [
            {
                "titre": "1. Présentation de l'imprimante PX-200",
                "texte": (
                    "La PX-200 est une imprimante jet d'encre couleur A4 destinée aux petits bureaux. "
                    "Elle dispose d'un écran de contrôle LCD de 2,4 pouces situé au-dessus du panneau "
                    "de commande, d'un bouton Marche/Arrêt, d'un bouton Annuler (X) et d'un bouton "
                    "Reprendre (flèche). Un voyant d'état (LED) placé à gauche de l'écran indique l'état "
                    "général de l'appareil : vert fixe = prête, vert clignotant = impression en cours, "
                    "orange clignotant = intervention de l'utilisateur requise, rouge fixe = erreur "
                    "matérielle.\n\n"
                    "Lorsqu'une intervention est nécessaire, l'écran affiche un pictogramme. Les "
                    "pictogrammes sont décrits au chapitre 3 « Voyants et pictogrammes de l'écran ». "
                    "Le numéro de série (format PX200-XXXX) figure sur l'étiquette au dos de l'appareil."
                ),
                "figures": [],
            },
            {
                "titre": "2. Installation des cartouches",
                "texte": (
                    "La PX-200 utilise quatre cartouches : noir (N), cyan (C), magenta (M) et jaune (J). "
                    "Ouvrez le capot avant, attendez que le chariot se place au centre, puis appuyez sur "
                    "la languette de la cartouche à remplacer. Insérez la nouvelle cartouche jusqu'au "
                    "déclic et refermez le capot. L'imprimante lance automatiquement un cycle "
                    "d'initialisation d'environ 90 secondes pendant lequel le voyant vert clignote.\n\n"
                    "Utilisez uniquement des cartouches d'origine de la série PX. Les dommages causés "
                    "par des cartouches non d'origine ne sont pas couverts par la garantie."
                ),
                "figures": [],
            },
            {
                "titre": "3. Voyants et pictogrammes de l'écran",
                "texte": (
                    "Le tableau suivant décrit les pictogrammes affichés sur l'écran de la PX-200. "
                    "Un pictogramme qui clignote est toujours accompagné du voyant d'état orange "
                    "clignotant."
                ),
                "figures": [
                    (
                        picto_goutte_encre,
                        "Figure 3.1 — Pictogramme goutte d'encre orange avec point d'exclamation. "
                        "Signification : niveau d'encre bas ou cartouche vide. Le voyant d'état "
                        "clignote en orange. Action : remplacer la cartouche indiquée (voir chapitre 2). "
                        "L'impression peut continuer quelques pages en appuyant sur Reprendre.",
                    ),
                    (
                        picto_bourrage_papier,
                        "Figure 3.2 — Pictogramme feuille barrée d'une croix rouge. Signification : "
                        "bourrage papier. Action : ouvrir le capot arrière, retirer délicatement la "
                        "feuille coincée puis appuyer sur Reprendre (voir chapitre 4).",
                    ),
                    (
                        picto_erreur_generale,
                        "Figure 3.3 — Pictogramme triangle rouge avec point d'exclamation. "
                        "Signification : erreur générale du mécanisme (chariot bloqué). Le voyant "
                        "d'état est rouge fixe. Action : éteindre l'appareil, retirer tout objet "
                        "étranger, rallumer. Si l'erreur persiste, contacter le service après-vente.",
                    ),
                    (
                        picto_wifi,
                        "Figure 3.4 — Pictogramme Wi-Fi bleu. Fixe : imprimante connectée au réseau. "
                        "Clignotant : connexion en cours ou échec de connexion. Action : relancer "
                        "l'assistant de configuration réseau depuis le menu Paramètres > Réseau.",
                    ),
                ],
            },
            {
                "titre": "4. Dépannage",
                "texte": (
                    "Bourrage papier : ouvrez le capot arrière en tirant les deux loquets gris, retirez "
                    "la feuille en la tirant vers vous avec les deux mains pour ne pas la déchirer. "
                    "Vérifiez qu'aucun morceau de papier ne reste dans le rouleau d'entraînement.\n\n"
                    "Impressions pâles ou striées : lancez un nettoyage des têtes depuis Paramètres > "
                    "Maintenance > Nettoyage des têtes. Si le problème persiste après trois nettoyages, "
                    "remplacez la cartouche concernée.\n\n"
                    "Voyant orange clignotant sans pictogramme : mettez l'imprimante hors tension "
                    "pendant 30 secondes puis rallumez-la. Si le voyant continue de clignoter, effectuez "
                    "une réinitialisation : maintenez les boutons Annuler et Reprendre enfoncés pendant "
                    "5 secondes.\n\n"
                    "Garantie : la PX-200 est garantie 24 mois à compter de la date d'achat. La "
                    "vérification de la garantie se fait à partir du numéro de série."
                ),
                "figures": [],
            },
        ],
    },
    "manuel_lx50.pdf": {
        "titre": "Imprimante laser LX-50 — Guide de dépannage",
        "pages": [
            {
                "titre": "1. Voyants de la LX-50",
                "texte": (
                    "La LX-50 est une imprimante laser monochrome. Son panneau comporte un écran "
                    "monochrome et un voyant d'état. Voyant vert fixe : prête. Voyant orange fixe : "
                    "toner presque vide. Voyant rouge clignotant : intervention requise. "
                    "Le numéro de série a le format LX50-XXXX."
                ),
                "figures": [
                    (
                        picto_tambour,
                        "Figure 1.1 — LX-50 : pictogramme tambour avec point d'exclamation orange. "
                        "Signification : tambour d'imagerie en fin de vie (environ 12 000 pages). "
                        "Action : commander et remplacer le tambour DR-50.",
                    ),
                    (
                        picto_surchauffe,
                        "Figure 1.2 — LX-50 : pictogramme thermomètre rouge. Signification : "
                        "surchauffe de l'unité de fusion. Action : éteindre l'imprimante et la laisser "
                        "refroidir 30 minutes. Ne jamais toucher l'unité de fusion.",
                    ),
                    (
                        picto_mise_a_jour,
                        "Figure 1.3 — LX-50 : pictogramme flèche circulaire verte. Signification : "
                        "mise à jour du micrologiciel en cours. Action : ne pas éteindre l'appareil.",
                    ),
                ],
            },
        ],
    },
}


def _texte_pdf(texte: str) -> str:
    """Les polices de base du PDF ne couvrent pas certains caractères typographiques."""
    return texte.replace("—", "-").replace("’", "'")


def generer_manuels():
    DOSSIER_MANUELS.mkdir(parents=True, exist_ok=True)
    for nom_fichier, manuel in MANUELS.items():
        doc = fitz.open()
        for page_def in manuel["pages"]:
            page = doc.new_page(width=595, height=842)  # A4
            page.insert_text((50, 50), _texte_pdf(manuel["titre"]), fontsize=9, color=(0.4, 0.4, 0.4))
            page.insert_text((50, 85), _texte_pdf(page_def["titre"]), fontsize=16)
            y = 105
            hauteur_texte = 320 if not page_def["figures"] else 70
            page.insert_textbox(fitz.Rect(50, y, 545, y + hauteur_texte), _texte_pdf(page_def["texte"]), fontsize=11)
            y += hauteur_texte + 10
            for fabrique, legende in page_def["figures"]:
                page.insert_image(fitz.Rect(50, y, 140, y + 90), stream=_png(fabrique()))
                page.insert_textbox(fitz.Rect(155, y + 5, 545, y + 90), _texte_pdf(legende), fontsize=10)
                y += 115
        doc.save(DOSSIER_MANUELS / nom_fichier)
        doc.close()
        print(f"Manuel généré : {DOSSIER_MANUELS / nom_fichier}")


# --------------------------------------------------------------------------
# Photo de l'écran envoyée par le client (img_px200_01)
# --------------------------------------------------------------------------
def generer_photo_ecran():
    DOSSIER_PHOTOS.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (800, 520), (45, 45, 50))  # façade de l'imprimante
    d = ImageDraw.Draw(img)
    d.text((40, 25), "PX-200", fill=(200, 200, 200), font=_police(34))
    # voyant d'état orange (clignotant au moment de la photo)
    d.ellipse((50, 210, 100, 260), fill=ORANGE)
    d.ellipse((38, 198, 112, 272), outline=(250, 190, 90), width=4)
    # écran LCD
    d.rounded_rectangle((150, 110, 650, 400), radius=12, fill=(185, 205, 190))
    picto = picto_goutte_encre().resize((180, 180))
    picto_fond = Image.new("RGB", picto.size, (185, 205, 190))
    masque = Image.eval(picto.convert("L"), lambda p: 255 if p < 240 else 0)
    picto_fond.paste(picto, (0, 0), masque)
    img.paste(picto_fond, (310, 140))
    d.text((300, 335), "Cartouche C", fill=(30, 30, 30), font=_police(30))
    # boutons Annuler (X) et Reprendre (>)
    d.ellipse((690, 150, 750, 210), fill=(90, 90, 95))
    d.text((708, 158), "X", fill="white", font=_police(36))
    d.ellipse((690, 290, 750, 350), fill=(90, 90, 95))
    d.text((708, 298), ">", fill="white", font=_police(36))
    chemin = DOSSIER_PHOTOS / "img_px200_01.png"
    img.save(chemin)
    print(f"Photo générée : {chemin}")


# --------------------------------------------------------------------------
# Registre des garanties
# --------------------------------------------------------------------------
GARANTIES = [
    # numero_serie, modele, client, date_achat, duree_mois
    ("PX200-0042", "PX-200", "Client 0042", "2025-06-12", 24),
    ("PX200-0017", "PX-200", "Client 0017", "2023-09-03", 24),
    ("PX200-0108", "PX-200", "Client 0108", "2024-12-20", 24),
    ("LX50-0005", "LX-50", "Client 0005", "2024-02-14", 12),
    ("LX50-0311", "LX-50", "Client 0311", "2026-04-01", 12),
]


def generer_registre():
    REGISTRE_GARANTIE.parent.mkdir(parents=True, exist_ok=True)
    REGISTRE_GARANTIE.unlink(missing_ok=True)
    with closing(sqlite3.connect(REGISTRE_GARANTIE)) as cnx, cnx:
        cnx.execute(
            """CREATE TABLE garanties (
                   numero_serie TEXT PRIMARY KEY,
                   modele       TEXT NOT NULL,
                   client       TEXT NOT NULL,
                   date_achat   TEXT NOT NULL,
                   duree_mois   INTEGER NOT NULL
               )"""
        )
        cnx.executemany("INSERT INTO garanties VALUES (?, ?, ?, ?, ?)", GARANTIES)
    print(f"Registre de garantie généré : {REGISTRE_GARANTIE} ({len(GARANTIES)} appareils)")


if __name__ == "__main__":
    generer_manuels()
    generer_photo_ecran()
    generer_registre()
