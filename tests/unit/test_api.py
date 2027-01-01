"""The local API: what it accepts, what it refuses, and a full run with a fake pipeline."""

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

import api


class FakeOrchestrator:
    def __init__(self, on_event):
        self.on_event = on_event

    def process_paper(self, pdf_path, paper_base):
        for state in ("running", "done"):
            self.on_event({"agent": "ingest", "state": state, "seconds": 0.1})
        return {"paper_base": paper_base, "errors": [], "stages": {
            "ingestion": {"data": {"text": "We train with a batch size of 256 images."}},
            "code_generation": {"data": {"files": [{"path": "model.py", "content": "x = 1"}]}}}}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "Orchestrator", FakeOrchestrator)
    return TestClient(api.app, base_url="http://localhost:8000")


def test_run_from_start_to_finish(client):
    reply = client.post("/api/runs", files={"file": ("a paper.pdf", b"%PDF-1.4 test")})
    assert reply.status_code == 202
    for _ in range(50):
        run = client.get(f"/api/runs/{reply.json()['id']}").json()
        if run["status"] != "running":
            break
        time.sleep(0.05)
    assert run["status"] == "done"
    assert run["name"] == "a_paper"
    assert run["result"]["files"][0]["path"] == "model.py"
    assert run["steps"][0]["state"] == "done"
    with api.busy:  # the lock was given back
        pass


@pytest.fixture(autouse=True)
def empty(monkeypatch):
    for name in ("runs", "papers", "ideas"):
        monkeypatch.setattr(api, name, {})


def wait():
    with api.busy:
        pass


def test_answers_a_question_about_a_finished_paper(client, monkeypatch):
    class Router:
        def chat_json(self, role, messages):
            return {"found": True, "answer": "256 images.", "quotes": [{"paper": 1, "quote": "a batch size of 256 images"}]}

    monkeypatch.setattr(api, "LLMRouter", Router)
    run_id = client.post("/api/runs", files={"file": ("a.pdf", b"%PDF")}).json()["id"]
    wait()
    assert client.get("/api/papers").json()[0]["id"] == run_id
    reply = client.post("/api/ask", json={"question": "What batch size?", "papers": [run_id, "gone"]})
    assert reply.json()["quotes"] == [{"paper": "a", "quote": "a batch size of 256 images"}]
    assert client.post("/api/ask", json={"question": "x" * 500, "papers": [run_id]}).status_code == 422
    assert client.post("/api/ask", json={"question": "What batch size?", "papers": ["nope"]}).status_code == 404
    assert client.delete(f"/api/papers/{run_id}").status_code == 204
    assert client.get("/api/papers").json() == []


def test_adds_a_paper_without_writing_code(client, monkeypatch):
    monkeypatch.setattr(api.IngestAgent, "_extract", lambda self, path, name: {"text": "word " * 100})
    reply = client.post("/api/papers", files={"file": ("My_first  paper.pdf", b"%PDF")})
    assert reply.status_code == 201
    assert (reply.json()["title"], reply.json()["words"]) == ("My first paper", 100)
    monkeypatch.setattr(api.IngestAgent, "_extract", lambda self, path, name: {"text": ""})
    assert client.post("/api/papers", files={"file": ("scan.pdf", b"%PDF")}).status_code == 422


def test_finds_ideas_and_builds_one(client, monkeypatch):
    monkeypatch.setattr(api, "suggest_ideas", lambda run, router, search: {"papers": [{"title": "New"}], "ideas": [{"id": 1, "paper": 1}]})
    monkeypatch.setattr(api, "apply_idea", lambda run, idea, paper, router, on_step: {"idea": idea["id"], "from": paper["title"]})
    run_id = client.post("/api/runs", files={"file": ("a.pdf", b"%PDF")}).json()["id"]
    wait()
    assert client.post(f"/api/runs/{run_id}/ideas/1").status_code == 404  # no ideas yet
    assert client.post(f"/api/runs/{run_id}/ideas").status_code == 202
    wait()
    assert client.post(f"/api/runs/{run_id}/ideas/1").status_code == 202
    wait()
    state = client.get(f"/api/runs/{run_id}/ideas").json()
    assert state["step"] is None and state["applied"]["1"]["from"] == "New"


def test_says_why_ideas_failed(client, monkeypatch):
    def fail(*_):
        raise RuntimeError("The paper search found nothing.")

    monkeypatch.setattr(api, "suggest_ideas", fail)
    assert client.post("/api/runs/transformer/ideas").status_code == 202  # a saved example
    wait()
    assert client.get("/api/runs/transformer/ideas").json()["error"] == "The paper search found nothing."
    for bad in ("nope", "index"):
        assert client.post(f"/api/runs/{bad}/ideas").status_code == 404


def test_refuses_files_that_are_not_pdfs(client):
    assert client.post("/api/runs", files={"file": ("a.pdf", b"hello")}).status_code == 415


def test_refuses_a_second_paper_while_busy(client):
    with api.busy:
        assert client.post("/api/runs", files={"file": ("a.pdf", b"%PDF")}).status_code == 409


@pytest.mark.parametrize("headers", [{"origin": "https://evil.example"}, {"host": "evil.example"}])
def test_refuses_other_websites(client, headers):
    assert client.get("/api/health", headers=headers).status_code == 403


def test_unknown_run(client):
    assert client.get("/api/runs/nope").status_code == 404
