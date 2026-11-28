"""Serveur MCP du service après-vente.

Publie l'outil distant `rag_multimodal` (transport Streamable HTTP). Derrière cet outil,
l'agent RAG (agent_rag.py) recherche des passages et des figures dans les manuels puis
produit une réponse sourcée.

Usage : uv run mcp_server.py          -> http://localhost:24000/mcp
"""

from mcp.server.mcpserver import MCPServer

import agent_rag
from config import MCP_HOTE, MCP_PORT

mcp = MCPServer(name="sav-documentation")


@mcp.tool()
def rag_multimodal(question: str, image_ref: str | None = None) -> str:
    """Répond à une question de dépannage à partir des manuels constructeur (texte et figures).

    Args:
        question: la question du client, reformulée de façon complète (modèle de l'appareil,
            symptôme, voyant, pictogramme...).
        image_ref: référence de la photo de l'écran jointe par le client (ex. "img_px200_01"),
            ou None s'il n'y a pas de photo.

    Returns:
        Une réponse en Markdown citant ses sources (manuel, page, figure).
    """
    print(f"[rag_multimodal] question={question!r} image_ref={image_ref!r}")
    try:
        return agent_rag.repondre(question, image_ref)
    except (ValueError, FileNotFoundError, RuntimeError) as erreur:
        return f"Erreur : {erreur}"
    except Exception as erreur:  # ex. clé API invalide, service indisponible
        print(f"[rag_multimodal] erreur inattendue : {erreur!r}")
        return f"Erreur technique lors de la recherche documentaire ({type(erreur).__name__})."


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host=MCP_HOTE, port=MCP_PORT)
