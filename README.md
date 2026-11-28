# Activité pratique — Service après-vente agentique (LangGraph · MCP · RAG multimodal)

Le service après-vente d'un distributeur d'appareils électroniques automatise deux types de demandes :

| Catégorie       | Agent                | Outil                                   | Nature de l'outil                        |
|-----------------|----------------------|-----------------------------------------|------------------------------------------|
| `documentation` | `agent_documentaire` | `rag_multimodal`                        | **distant** : serveur MCP, appelé via un client MCP (Streamable HTTP) |
| `garantie`      | `agent_garantie`     | `consulter_garantie`                    | **local** : `@tool` LangChain, registre SQLite en lecture seule |

## Architecture

```
                         START
                           │ question + photo / capture d'écran
                           ▼
              ┌────► Agent orchestrateur ──── réponse finale ───► END
              │        │              │
              │        ▼              ▼
              │ agent_documentaire   agent_garantie ──► LLM
              │   │      ▲             │     ▲
              │   ▼      │             ▼     │
              │ ToolNode (MCP)       ToolNode ──► consulter_garantie (@tool, SQLite ro)
              │   │
              │   │ MCP · Streamable HTTP
              │   ▼
              │ Serveur MCP ──► rag_multimodal (@tool) ──► Agent RAG ──► ChromaDB
              │                                                         ▲      ▲
              │                                     Embeddings (texte) ─┘      └─ Embeddings (images)
              │                                                  PDF ─► Texte / Images
              └── chaque agent spécialisé rend la main à l'orchestrateur
```

* **Orchestrateur** ([graph.py](graph.py)) : analyse la demande via une sortie structurée
  (`Classification`) → une seule catégorie, extraction de la référence photo et du numéro de série.
  Il route vers l'agent spécialisé, puis termine (`END`) dès que `reponse_finale` est présente dans l'état.
* **Agents spécialisés** : boucle LLM ⇄ `ToolNode` ; sans appel d'outil, l'agent écrit
  `reponse_finale` et rend la main à l'orchestrateur.
* **Serveur MCP** ([mcp_server.py](mcp_server.py)) : publie `rag_multimodal(question, image_ref)` (SDK `mcp` 2.x, `MCPServer`).
* **Client MCP** ([client_mcp.py](client_mcp.py)) : `mcp.Client` + `convertir_outil` (approche du repo de référence) transforme
  l'outil distant en `StructuredTool` utilisé par le `ToolNode` de l'agent documentaire ; la session reste ouverte pendant l'exécution.
* **Agent RAG** ([agent_rag.py](agent_rag.py)) — graphe LangGraph côté serveur :
  1. `analyser_photo` : le LLM vision décrit la photo du client (`img_px200_01` → `data/photos/img_px200_01.png`) ;
  2. `rechercher` : recherche sémantique dans ChromaDB (passages **et** figures) à partir de la question + description ;
  3. `generer` : le LLM multimodal reçoit la question, la photo, les passages et les **images des figures**
     et produit une réponse citant ses sources (`[P1]`, `[F1]` + section *Sources* : manuel, page, figure).
* **Indexation** ([indexation.py](indexation.py)) : PyMuPDF extrait texte et images des PDF ; chaque
  figure est décrite par le LLM vision, sa description + légende sont vectorisées, et le chemin de l'image
  est conservé en métadonnée.
* **Registre de garantie** ([outils_garantie.py](outils_garantie.py)) : SQLite ouvert avec `mode=ro`
  (toute écriture est refusée par le moteur).

## Modèles

| `FOURNISSEUR`      | LLM multimodal (vision + outils) | Embeddings               |
|--------------------|----------------------------------|--------------------------|
| `ollama` (défaut)  | `qwen3-vl:4b-instruct`           | `nomic-embed-text`       |
| `openai`           | `gpt-4.1-mini`                   | `text-embedding-3-small` |

Le choix se fait dans [config.py](config.py) (`creer_llm`, `creer_embeddings`). Chaque fournisseur a sa
propre base ChromaDB : après un changement de fournisseur, relancer `uv run indexation.py`.

## Structure

```
├── config.py            # chemins, modèles, URL du serveur MCP
├── generer_donnees.py   # génère manuels PDF, photo img_px200_01, registre de garantie
├── indexation.py        # PDF -> passages + figures -> ChromaDB
├── agent_rag.py         # agent RAG multimodal (côté serveur)
├── mcp_server.py        # serveur MCP : outil rag_multimodal
├── client_mcp.py        # client MCP : outils MCP -> outils LangChain (convertir_outil)
├── outils_garantie.py   # outil local consulter_garantie
├── graph.py             # orchestrateur LangGraph + agents spécialisés
├── main.py              # exécution (exemples, demande unique, mode interactif)
├── tests/               # tests sans appel au LLM
└── data/
    ├── manuels/         # manuel_px200.pdf, manuel_lx50.pdf
    ├── photos/          # img_px200_01.png
    └── registre_garantie.db
```

## Installation et exécution

```bash
uv sync
cp .env.example .env          # FOURNISSEUR=ollama (défaut) ou openai + OPENAI_API_KEY

# Avec Ollama (local, sans clé API)
ollama pull qwen3-vl:4b-instruct   # LLM multimodal : vision + appels d'outils
ollama pull nomic-embed-text       # embeddings

uv run generer_donnees.py     # (déjà fait) manuels, photo, registre
uv run indexation.py          # construit data/chroma_db_<fournisseur>

# Terminal 1 : serveur MCP (http://localhost:24000/mcp)
uv run mcp_server.py

# Terminal 2 : orchestrateur
uv run main.py --exemples
uv run main.py "Ma PX-200 affiche une feuille barrée d'une croix rouge, que faire ?"
uv run main.py "Que signifie ce pictogramme ?" --image img_px200_01
uv run main.py                # mode interactif
uv run main.py --mermaid      # graphe de l'orchestrateur au format Mermaid
```

Tester le serveur MCP seul : `npx @modelcontextprotocol/inspector` → `http://localhost:24000/mcp`.

Tests (sans clé API) : `uv run python -m unittest discover tests -v`

> Mac Intel : `pyproject.toml` contraint `onnxruntime`, `pymupdf` et `cryptography` aux dernières versions
> publiées avec des wheels x86_64 (sinon compilation depuis les sources).

## Exemples de l'énoncé

**Exemple 1 — Assistance documentaire**
« Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ? »
(photo `img_px200_01`) → catégorie `documentation` · `agent_documentaire` → `rag_multimodal`.
La photo montre une goutte d'encre orange avec « ! » et le voyant orange : le RAG l'associe à la
*Figure 3.1* du manuel PX-200 (page 3) — niveau d'encre bas / cartouche vide, à remplacer.

**Exemple 2 — Vérification de garantie**
« Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042. »
→ catégorie `garantie` · `agent_garantie` → `consulter_garantie("PX200-0042")` :
PX-200 achetée le 12/06/2025, garantie 24 mois → couverte jusqu'au 12/06/2027.

Autres numéros du registre : `PX200-0017` (expirée), `PX200-0108`, `LX50-0005` (expirée), `LX50-0311`.
