"""Client MCP : convertit les outils publiés par le serveur MCP en outils LangChain.

Les outils obtenus sont utilisés par l'agent documentaire (via son ToolNode). La session MCP
doit rester ouverte pendant toute l'exécution du graphe :

    async with Client(MCP_URL) as client:
        outils = await charger_outils_mcp(client)
"""

import json

from langchain_core.tools import StructuredTool, ToolException
from mcp import Client


def convertir_outil(client: Client, outil) -> StructuredTool:
    async def appeler(**arguments) -> str:
        resultat = await client.call_tool(outil.name, arguments=arguments)
        if resultat.is_error:
            texte = " ".join(getattr(bloc, "text", "") for bloc in resultat.content)
            raise ToolException(f"Échec de l'outil MCP {outil.name} : {texte}")

        contenu = resultat.structured_content
        if contenu is None:
            contenu = [bloc.model_dump(mode="json") for bloc in resultat.content]
        if isinstance(contenu, dict) and set(contenu) == {"result"}:
            contenu = contenu["result"]
        return contenu if isinstance(contenu, str) else json.dumps(contenu, ensure_ascii=False)

    return StructuredTool.from_function(
        coroutine=appeler,
        name=outil.name,
        description=outil.description or outil.name,
        args_schema=outil.input_schema,
        handle_tool_error=True,  # l'erreur est renvoyée à l'agent au lieu d'interrompre le graphe
    )


async def charger_outils_mcp(client: Client, noms: set[str] | None = None) -> list[StructuredTool]:
    catalogue = await client.list_tools()
    return [convertir_outil(client, o) for o in catalogue.tools if noms is None or o.name in noms]
