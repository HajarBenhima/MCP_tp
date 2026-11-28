"""Orchestrateur LangGraph du service après-vente.

                       START
                         │  question (+ référence photo)
                         ▼
            ┌──────► orchestrateur ──── réponse finale ───► END
            │        │           │
            │        ▼           ▼
            │  agent_documentaire   agent_garantie
            │     ▲      │             ▲     │
            │     │      ▼             │     ▼
            │  outils_documentaires  outils_garantie
            │  (ToolNode : client MCP  (ToolNode : @tool local
            │   -> rag_multimodal)      consulter_garantie)
            └── l'agent spécialisé rend la main à l'orchestrateur

- L'orchestrateur classe la demande dans UNE catégorie (documentation | garantie) et
  sélectionne l'agent spécialisé ; il termine l'exécution dès qu'une réponse finale existe.
- agent_documentaire : outil distant rag_multimodal publié par le serveur MCP (client_mcp.py).
- agent_garantie     : outil local consulter_garantie (registre en lecture seule).
"""

from datetime import date
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from config import creer_llm
from outils_garantie import consulter_garantie

AGENT_PAR_CATEGORIE = {
    "documentation": "agent_documentaire",
    "garantie": "agent_garantie",
}


# --------------------------------------------------------------------------
# État partagé
# --------------------------------------------------------------------------
class EtatSAV(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    categorie: Literal["documentation", "garantie"]
    agent: str
    image_ref: str | None
    numero_serie: str | None
    reponse_finale: str | None


class Classification(BaseModel):
    """Résultat de l'analyse de la demande par l'orchestrateur."""

    categorie: Literal["documentation", "garantie"] = Field(
        description=(
            "documentation : dépannage, signification d'un voyant/pictogramme/message, utilisation "
            "de l'appareil. garantie : vérifier si un appareil est encore couvert par la garantie."
        )
    )
    image_ref: str | None = Field(
        default=None, description="Référence de la photo jointe (ex. img_px200_01) si mentionnée, sinon null."
    )
    numero_serie: str | None = Field(
        default=None, description="Numéro de série de l'appareil (ex. PX200-0042) s'il est mentionné, sinon null."
    )
    justification: str = Field(description="Justification courte du choix de la catégorie.")


CONSIGNES_ORCHESTRATEUR = """Tu es l'orchestrateur du service après-vente d'un distributeur d'appareils électroniques.
Analyse la demande du client et classe-la dans UNE SEULE catégorie : documentation ou garantie.
Extrais aussi la référence de la photo jointe et le numéro de série s'ils sont présents."""


def consignes_documentaire(etat: EtatSAV) -> str:
    photo = etat.get("image_ref")
    return f"""Tu es agent_documentaire, l'agent de dépannage du service après-vente.
Pour répondre, appelle l'outil rag_multimodal, qui interroge les manuels constructeur (texte et figures).
- Passe-lui la question complète du client (modèle, symptôme, voyant, pictogramme).
- Photo jointe par le client : {f'image_ref = "{photo}"' if photo else "aucune (image_ref = null)"}.
Une fois le résultat obtenu, rédige la réponse finale au client en français (Markdown), claire et
actionnable, en CONSERVANT les références aux sources (manuel, page, figure). N'invente rien."""


def consignes_garantie(etat: EtatSAV) -> str:
    numero = etat.get("numero_serie")
    return f"""Tu es agent_garantie, l'agent de vérification de garantie du service après-vente.
Nous sommes le {date.today().isoformat()}.
Numéro de série détecté : {numero or "aucun"}.
- Utilise l'outil consulter_garantie pour vérifier la garantie à partir du numéro de série.
- Si aucun numéro de série n'est fourni, demande-le au client sans appeler l'outil.
Rédige la réponse finale en français (Markdown) : statut de la garantie, modèle, date d'achat,
date de fin de garantie et jours restants le cas échéant. N'invente aucune information."""


# --------------------------------------------------------------------------
# Construction du graphe
# --------------------------------------------------------------------------
def derniere_question(etat: EtatSAV) -> str:
    return next(m.content for m in reversed(etat["messages"]) if isinstance(m, HumanMessage))


def construire_graphe(outils_documentaires: list[BaseTool], llm: BaseChatModel | None = None):
    llm = llm or creer_llm()
    classifieur = llm.with_structured_output(Classification)

    # ---- Orchestrateur -------------------------------------------------------
    async def orchestrateur(etat: EtatSAV) -> EtatSAV:
        if etat.get("reponse_finale"):
            return {}  # un agent spécialisé a rendu la main avec une réponse finale -> END
        decision: Classification = await classifieur.ainvoke(
            [SystemMessage(CONSIGNES_ORCHESTRATEUR), HumanMessage(derniere_question(etat))]
        )
        agent = AGENT_PAR_CATEGORIE[decision.categorie]
        print(f"[orchestrateur] catégorie={decision.categorie} -> {agent} ({decision.justification})")
        return {
            "categorie": decision.categorie,
            "agent": agent,
            "image_ref": decision.image_ref,
            "numero_serie": decision.numero_serie,
        }

    def router_orchestrateur(etat: EtatSAV) -> str:
        return END if etat.get("reponse_finale") else etat["agent"]

    # ---- Agents spécialisés (LLM + ToolNode) ---------------------------------
    def creer_agent(nom: str, consignes, outils: list[BaseTool]):
        llm_outils = llm.bind_tools(outils)

        async def agent(etat: EtatSAV) -> EtatSAV:
            reponse: AIMessage = await llm_outils.ainvoke([SystemMessage(consignes(etat)), *etat["messages"]])
            reponse.name = nom
            if reponse.tool_calls:
                print(f"[{nom}] appel d'outil : {[(c['name'], c['args']) for c in reponse.tool_calls]}")
                return {"messages": [reponse]}
            return {"messages": [reponse], "reponse_finale": reponse.content}  # rend la main

        return agent

    def router_agent(nom_outils: str):
        def router(etat: EtatSAV) -> str:
            dernier = etat["messages"][-1]
            return nom_outils if getattr(dernier, "tool_calls", None) else "orchestrateur"

        return router

    graphe = StateGraph(EtatSAV)
    graphe.add_node("orchestrateur", orchestrateur)
    graphe.add_node("agent_documentaire", creer_agent("agent_documentaire", consignes_documentaire, outils_documentaires))
    graphe.add_node("outils_documentaires", ToolNode(outils_documentaires))
    graphe.add_node("agent_garantie", creer_agent("agent_garantie", consignes_garantie, [consulter_garantie]))
    graphe.add_node("outils_garantie", ToolNode([consulter_garantie]))

    graphe.add_edge(START, "orchestrateur")
    graphe.add_conditional_edges(
        "orchestrateur",
        router_orchestrateur,
        {"agent_documentaire": "agent_documentaire", "agent_garantie": "agent_garantie", END: END},
    )
    graphe.add_conditional_edges(
        "agent_documentaire",
        router_agent("outils_documentaires"),
        {"outils_documentaires": "outils_documentaires", "orchestrateur": "orchestrateur"},
    )
    graphe.add_edge("outils_documentaires", "agent_documentaire")
    graphe.add_conditional_edges(
        "agent_garantie",
        router_agent("outils_garantie"),
        {"outils_garantie": "outils_garantie", "orchestrateur": "orchestrateur"},
    )
    graphe.add_edge("outils_garantie", "agent_garantie")
    return graphe.compile()
