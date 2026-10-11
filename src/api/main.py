"""
Step 9.1: REST API (FastAPI)
----------------------------
Exposes the whole project over HTTP, so other programs (a web UI, a notebook,
another service) can use it:

    GET  /health                 is the service up?
    POST /search                 literature search (retrieval only, no LLM)
    POST /ask                    RAG question answering with citations
    POST /band-structure         band gaps of a lattice
    POST /band-structure/plot    the same, as a PNG dispersion diagram
    POST /design                 NSGA-II inverse design
    POST /compare                local resonance vs inertial amplification
    POST /agent                  the tool-calling agent, with conversation memory

The request bodies reuse the same Pydantic schemas the agent uses (Step 7.4),
so the API and the agent always agree on inputs, units and validation.

Run from the project root:
    uvicorn src.api.main:app --reload
then open http://127.0.0.1:8000/docs for interactive documentation.
"""

import tempfile
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from src.tools.agent_tools import (BandStructureInput, CompareInput, DesignInput,
                                   compare_mechanisms, compute_band_structure,
                                   design_lattice_tool)
from src.tools.band_structure import band_structure, plot_dispersion

app = FastAPI(
    title="Metamaterial Design Assistant API",
    description="Literature search (RAG), band-structure computation, NSGA-II inverse design "
                "and a tool-calling agent for vibration metamaterials.",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Helpers: heavy parts (embedding model, LLM) are imported only when first used,
# which keeps start-up fast and lets the tests replace them with fakes.
# ---------------------------------------------------------------------------
def _search(query, k):
    from src.rag.retriever import search
    return search(query, k=k)


def _rag_answer(question):
    from src.rag.qa import answer
    return answer(question)


def _new_agent():
    from src.agent.agent import Agent
    return Agent()


def _raise_if_error(result):
    """Tools report problems as {"error": ...}; turn that into HTTP 400."""
    if isinstance(result, dict) and "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return result


def _llm_call(function, *args):
    """Run an LLM-backed function; report quota problems as 503 Service Unavailable."""
    try:
        return function(*args)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


# ---------------------------------------------------------------------------
# Request models (the computation endpoints reuse the agent's schemas)
# ---------------------------------------------------------------------------
class SearchRequest(BaseModel):
    query: str = Field(min_length=3, description="Question or topic to search for.")
    k: int = Field(6, ge=1, le=20, description="Number of excerpts to return.")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, description="Question about the literature.")


class AgentRequest(BaseModel):
    question: str = Field(min_length=1, description="Message to the agent.")
    session_id: Optional[str] = Field(
        None, description="Leave empty to start a new conversation; send the returned "
                          "session_id to continue it.")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    from src.rag.config import EMBEDDING_MODEL, LLM_MODEL
    return {"status": "ok", "llm": LLM_MODEL, "embedding_model": EMBEDDING_MODEL}


@app.post("/search")
def search_papers(request: SearchRequest):
    hits = _search(request.query, request.k)
    return {"query": request.query,
            "results": [{"title": h["title"], "authors": h["authors"], "year": h["year"],
                         "page": h["page"], "score": h["score"], "text": h["text"]}
                        for h in hits]}


@app.post("/ask")
def ask(request: AskRequest):
    result = _llm_call(_rag_answer, request.question)
    return {"question": request.question, "answer": result["answer"],
            "refused": result.get("refused", False),
            "sources": [{k: s[k] for k in ("n", "title", "authors", "year", "page")}
                        for s in result["sources"] if s.get("cited")]}


@app.post("/band-structure")
def band_structure_endpoint(request: BandStructureInput):
    return _raise_if_error(compute_band_structure.invoke(request.model_dump()))


@app.post("/band-structure/plot", responses={200: {"content": {"image/png": {}}}})
def band_structure_plot(request: BandStructureInput):
    checked = _raise_if_error(compute_band_structure.invoke(
        {**request.model_dump(), "save_plot": False}))
    result = band_structure(checked["lattice"], **checked["params"])
    with tempfile.TemporaryDirectory() as folder:
        path = plot_dispersion(result, Path(folder) / "plot.png")
        png = Path(path).read_bytes()
    return Response(content=png, media_type="image/png")


@app.post("/design")
def design(request: DesignInput):
    return _raise_if_error(design_lattice_tool.invoke(request.model_dump()))


@app.post("/compare")
def compare(request: CompareInput):
    return _raise_if_error(compare_mechanisms.invoke(request.model_dump()))


# Conversations are kept in memory: simple, but they are lost on restart and
# not shared between server processes (a database would fix both).
SESSIONS = {}


@app.post("/agent")
def agent_endpoint(request: AgentRequest):
    session_id = request.session_id or str(uuid.uuid4())
    if request.session_id and request.session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="Unknown session_id. Leave it empty to start a new one.")
    agent = SESSIONS.setdefault(session_id, None) or _new_agent()
    SESSIONS[session_id] = agent
    result = _llm_call(agent.ask, request.question)
    return {"session_id": session_id, "answer": result["answer"],
            "tool_calls": [{"tool": c["tool"], "args": c["args"]} for c in result["tool_calls"]]}


@app.delete("/agent/{session_id}")
def end_session(session_id: str):
    if SESSIONS.pop(session_id, None) is None:
        raise HTTPException(status_code=404, detail="Unknown session_id.")
    return {"deleted": session_id}
