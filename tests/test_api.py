"""
Step 9.1: Tests for the REST API, using FastAPI's TestClient (no server needed).
The parts that need the vector database or Gemini are replaced with fakes.

Run from the project root:
    python -m pytest tests -v
"""

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import src.api.main as api
from src.agent.agent import Agent

client = TestClient(api.app)
DIATOMIC = {"lattice": "diatomic", "m1": 2.0, "m2": 1.0, "k": 1000.0}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200 and response.json()["status"] == "ok"


def test_band_structure():
    response = client.post("/band-structure", json=DIATOMIC)
    assert response.status_code == 200
    assert response.json()["band_gaps"][0]["lower_hz"] == 5.033


def test_missing_parameter_is_a_400_error():
    response = client.post("/band-structure", json={"lattice": "diatomic", "m1": 2.0, "m2": 1.0})
    assert response.status_code == 400 and "k" in response.json()["detail"]


def test_invalid_lattice_is_rejected_by_validation():
    response = client.post("/band-structure", json={"lattice": "pentagon", "k": 1.0})
    assert response.status_code == 422      # FastAPI validation error


def test_plot_endpoint_returns_a_png():
    response = client.post("/band-structure/plot", json=DIATOMIC)
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_design_bad_range_is_a_400_error():
    response = client.post("/design", json={"f_min": 5.0, "f_max": 2.0})
    assert response.status_code == 400


def test_search_uses_the_retriever(monkeypatch):
    fake_hit = {"title": "T", "authors": "A; B", "year": 2020, "page": 3, "score": 0.8, "text": "x"}
    monkeypatch.setattr(api, "_search", lambda query, k: [fake_hit] * k)
    response = client.post("/search", json={"query": "inertial amplification", "k": 2})
    assert response.status_code == 200 and len(response.json()["results"]) == 2


def test_ask_returns_only_cited_sources(monkeypatch):
    fake = {"answer": "IA uses levers [1].", "refused": False,
            "sources": [{"n": 1, "title": "T1", "authors": "A", "year": 2020, "page": 1, "cited": True},
                        {"n": 2, "title": "T2", "authors": "B", "year": 2021, "page": 2, "cited": False}]}
    monkeypatch.setattr(api, "_rag_answer", lambda question: fake)
    body = client.post("/ask", json={"question": "What is IA?"}).json()
    assert [s["title"] for s in body["sources"]] == ["T1"]


def test_quota_problem_is_a_503_error(monkeypatch):
    def out_of_quota(question):
        raise RuntimeError("Daily API quota used up.")
    monkeypatch.setattr(api, "_rag_answer", out_of_quota)
    assert client.post("/ask", json={"question": "anything"}).status_code == 503


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.replies.pop(0)


def test_agent_keeps_the_conversation_by_session(monkeypatch):
    llm = ScriptedLLM([AIMessage("first answer"), AIMessage("second answer")])
    monkeypatch.setattr(api, "_new_agent", lambda: Agent(llm=llm))
    first = client.post("/agent", json={"question": "hello"}).json()
    second = client.post("/agent", json={"question": "and?", "session_id": first["session_id"]}).json()
    assert second["answer"] == "second answer"
    assert len(api.SESSIONS[first["session_id"]].history) == 5   # system + 2 questions + 2 answers
    assert client.delete(f"/agent/{first['session_id']}").status_code == 200


def test_unknown_session_is_a_404_error():
    response = client.post("/agent", json={"question": "hi", "session_id": "does-not-exist"})
    assert response.status_code == 404
