"""Point d'entrée du service après-vente agentique.

Prérequis : serveur MCP démarré (uv run mcp_server.py) dans un autre terminal.

  uv run main.py --exemples                         # exécute les 2 exemples de l'énoncé
  uv run main.py "Ma PX-200 a un bourrage papier"   # une demande
  uv run main.py "Que signifie ce pictogramme ?" --image img_px200_01
  uv run main.py                                    # mode interactif
"""

import argparse
import asyncio

from langchain_core.messages import HumanMessage
from mcp import Client

from client_mcp import charger_outils_mcp
from config import MCP_URL
from graph import construire_graphe

EXEMPLES = [
    {
        "titre": "Exemple 1 — Assistance documentaire",
        "demande": (
            "Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la "
            "photo jointe ? La photo est fournie sous la référence img_px200_01."
        ),
        "categorie": "documentation",
        "agent": "agent_documentaire",
    },
    {
        "titre": "Exemple 2 — Vérification de garantie",
        "demande": "Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042.",
        "categorie": "garantie",
        "agent": "agent_garantie",
    },
]


async def traiter_demande(graphe, demande: str) -> dict:
    return await graphe.ainvoke({"messages": [HumanMessage(demande)], "reponse_finale": None})


def afficher(resultat: dict):
    print(f"\nCatégorie : {resultat.get('categorie')} · Agent : {resultat.get('agent')}")
    print("-" * 80)
    print(resultat.get("reponse_finale"))
    print("=" * 80)


async def main():
    parser = argparse.ArgumentParser(description="Service après-vente agentique (LangGraph + MCP)")
    parser.add_argument("demande", nargs="?", help="demande du client")
    parser.add_argument("--image", help="référence de la photo jointe (ex. img_px200_01)")
    parser.add_argument("--exemples", action="store_true", help="exécuter les exemples de l'énoncé")
    parser.add_argument("--mermaid", action="store_true", help="afficher le graphe au format Mermaid")
    args = parser.parse_args()

    # Client MCP : la session reste ouverte pendant toute l'exécution du graphe
    async with Client(MCP_URL) as client:
        outils_documentaires = await charger_outils_mcp(client, {"rag_multimodal"})
        graphe = construire_graphe(outils_documentaires)
        await executer(graphe, args)


async def executer(graphe, args):
    if args.mermaid:
        print(graphe.get_graph().draw_mermaid())
        return

    if args.exemples:
        for exemple in EXEMPLES:
            print(f"\n### {exemple['titre']}\n« {exemple['demande']} »")
            resultat = await traiter_demande(graphe, exemple["demande"])
            afficher(resultat)
            ok = resultat.get("categorie") == exemple["categorie"] and resultat.get("agent") == exemple["agent"]
            print(f"Attendu : {exemple['categorie']} · {exemple['agent']} -> {'OK' if ok else 'ÉCART'}\n")
        return

    if args.demande:
        demande = args.demande
        if args.image:
            demande += f" La photo est fournie sous la référence {args.image}."
        afficher(await traiter_demande(graphe, demande))
        return

    print("Service après-vente — tapez « exit » pour quitter.")
    while True:
        demande = input("\nVotre demande : ").strip()
        if demande.lower() in {"exit", "quit"}:
            break
        if demande:
            afficher(await traiter_demande(graphe, demande))


if __name__ == "__main__":
    asyncio.run(main())
