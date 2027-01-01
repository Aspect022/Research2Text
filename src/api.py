"""
Local API for the website in `web/`.

    python src/api.py

It writes and runs AI-generated code on this computer, so it only listens on
127.0.0.1 and refuses requests from other websites. Do not put it on a public server.
"""

import json
import logging
import os
import re
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List

import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent))

from agents.ingest_agent import IngestAgent
from agents.orchestrator import Orchestrator
from innovate import apply_idea, suggest_ideas
from llm_router import LLM_PROVIDER, LLMRouter
from paper_questions import MAX_QUESTION_CHARS, answer_question
from run_summary import summarize_run, summarize_steps
from search.academic_search import AcademicSearch

HOST, PORT = "127.0.0.1", int(os.getenv("PORT", "8000"))
MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_SAVED_RUNS = 20
MAX_PAPERS = 12
WEB = Path(__file__).resolve().parents[1] / "web"
WEB_BUILD = WEB / "dist"
EXAMPLES = WEB / "public" / "examples"
_LOCAL_HOST = re.compile(r"^(localhost|127\.0\.0\.1)(:\d+)?$")

logger = logging.getLogger(__name__)
app = FastAPI(title="Research2Text")
runs: Dict[str, Dict[str, Any]] = {}
papers: Dict[str, Dict[str, str]] = {}  # papers to ask questions about
ideas: Dict[str, Dict[str, Any]] = {}  # the work on ideas, by run or example
busy = threading.Lock()


@app.middleware("http")
async def only_this_computer(request: Request, call_next):
    """Stop other websites open in the browser from starting runs here."""
    origin = request.headers.get("origin")
    origin_host = origin.split("://", 1)[-1] if origin else "localhost"
    if not _LOCAL_HOST.match(request.headers.get("host", "")) or not _LOCAL_HOST.match(origin_host):
        return JSONResponse({"detail": "Only this computer can use the API."}, status_code=403)
    return await call_next(request)


@app.get("/api/health")
def health():
    return {"ok": True, "provider": LLM_PROVIDER, "busy": busy.locked()}


def _work(run_id: str, pdf: Path, name: str) -> None:
    run = runs[run_id]
    try:
        result = Orchestrator(on_event=run["events"].append).process_paper(pdf_path=pdf, paper_base=name)
        summary = summarize_run(result, run["events"])
        text = ((result["stages"].get("ingestion") or {}).get("data") or {}).get("text") or ""
        if text and len(papers) < MAX_PAPERS:
            papers[run_id] = {"title": name.replace("_", " "), "text": text}  # questions about it work right away
        if summary["files"]:
            run.update(result=summary, status="done")
        else:
            run.update(status="failed", error="; ".join(summary["errors"]) or "No code was written for this paper.")
    except Exception as exc:
        logger.exception("Run failed")
        run.update(status="failed", error=str(exc))
    finally:
        pdf.unlink(missing_ok=True)
        busy.release()


def _read_pdf(file: UploadFile) -> bytes:
    content = file.file.read(MAX_PDF_BYTES + 1)
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(413, "This PDF is larger than 25 MB.")
    if not content.startswith(b"%PDF"):
        raise HTTPException(415, "This file is not a PDF.")
    return content


@app.post("/api/papers", status_code=201)
def add_paper(file: UploadFile = File(...)):
    """Read a paper to ask questions about it. No code is written."""
    content = _read_pdf(file)
    if len(papers) >= MAX_PAPERS:
        raise HTTPException(409, f"You can ask about {MAX_PAPERS} papers at a time. Remove one first.")
    handle, path = tempfile.mkstemp(suffix=".pdf", prefix="r2t_")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(content)
        text = IngestAgent()._extract(Path(path), "paper").get("text") or ""
    except Exception:
        logger.exception("Could not read the PDF")
        text = ""
    finally:
        Path(path).unlink(missing_ok=True)
    if len(text.strip()) < 200:
        raise HTTPException(422, "No text was found in this PDF. Scanned papers do not work yet.")
    paper_id = uuid.uuid4().hex[:12]
    title = re.sub(r"[_\s]+", " ", Path(file.filename or "Paper").stem).strip()[:80] or "Paper"
    papers[paper_id] = {"title": title, "text": text}
    return {"id": paper_id, "title": title, "words": len(text.split())}


@app.get("/api/papers")
def list_papers():
    return [{"id": i, "title": p["title"], "words": len(p["text"].split())} for i, p in papers.items()]


@app.delete("/api/papers/{paper_id}", status_code=204)
def remove_paper(paper_id: str):
    papers.pop(paper_id, None)


@app.post("/api/runs", status_code=202)
def start_run(file: UploadFile = File(...)):
    content = _read_pdf(file)
    if not busy.acquire(blocking=False):
        raise HTTPException(409, "Another paper is being processed. Try again when it is done.")

    try:
        handle, path = tempfile.mkstemp(suffix=".pdf", prefix="r2t_")
        with os.fdopen(handle, "wb") as out:
            out.write(content)
        name = re.sub(r"[^\w-]+", "_", Path(file.filename or "paper").stem)[:60] or "paper"
        run_id = uuid.uuid4().hex[:12]
        while len(runs) >= MAX_SAVED_RUNS:
            runs.pop(next(iter(runs)))
        runs[run_id] = {"name": name, "status": "running", "events": [], "result": None}
        threading.Thread(target=_work, args=(run_id, Path(path), name), daemon=True).start()
    except Exception:
        busy.release()
        raise
    return {"id": run_id}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    run = runs.get(run_id)
    if not run:
        raise HTTPException(404, "This run was not found.")
    return {
        "id": run_id,
        "name": run["name"],
        "status": run["status"],
        "steps": summarize_steps(list(run["events"]), finished=run["status"] != "running"),
        "error": run.get("error"),
        "result": run["result"],
    }


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS)
    papers: List[str] = Field(min_length=1, max_length=MAX_PAPERS)


@app.post("/api/ask")
def ask(body: Question):
    chosen = [papers[i] for i in dict.fromkeys(body.papers) if i in papers]
    if not chosen:
        raise HTTPException(404, "These papers are no longer open. Add them again to ask about them.")
    try:
        return answer_question(chosen, body.question.strip(), LLMRouter())
    except RuntimeError as exc:
        raise HTTPException(502, str(exc))


def _finished_run(run_id: str) -> Dict[str, Any]:
    """A finished run from this session, or one of the saved examples."""
    if run_id in runs:
        if runs[run_id]["result"]:
            return runs[run_id]["result"]
        raise HTTPException(409, "This paper is not finished yet.")
    example = EXAMPLES / f"{run_id}.json"
    if re.fullmatch(r"[a-z0-9-]+", run_id) and run_id != "index" and example.is_file():
        return json.loads(example.read_text(encoding="utf-8"))
    raise HTTPException(404, "This paper was not found.")


def _in_background(run_id: str, step: str, work: Callable[[Dict[str, Any]], Dict[str, Any]]) -> None:
    """Do slow work on a run's ideas, one at a time. The page asks for the state until it is done."""
    if not busy.acquire(blocking=False):
        raise HTTPException(409, "Something else is running. Try again when it is done.")
    state = ideas.setdefault(run_id, {})
    state.update(step=step, error=None)

    def job() -> None:
        try:
            state.update(work(state))
        except RuntimeError as exc:
            state["error"] = str(exc)
        except Exception:
            logger.exception("Work on ideas failed")
            state["error"] = "This did not work. Look at the server's messages, then try again."
        finally:
            state["step"] = None
            busy.release()

    threading.Thread(target=job, daemon=True).start()


@app.post("/api/runs/{run_id}/ideas", status_code=202)
def find_ideas(run_id: str):
    run = _finished_run(run_id)
    _in_background(run_id, "search", lambda state: {**suggest_ideas(run, LLMRouter(), AcademicSearch()), "applied": {}})
    return {"ok": True}


@app.get("/api/runs/{run_id}/ideas")
def get_ideas(run_id: str):
    return ideas.get(run_id) or {"step": None}


@app.post("/api/runs/{run_id}/ideas/{idea_id}", status_code=202)
def make_change(run_id: str, idea_id: int):
    run = _finished_run(run_id)
    state = ideas.get(run_id) or {}
    idea = next((i for i in state.get("ideas", []) if i["id"] == idea_id), None)
    if not idea:
        raise HTTPException(404, "This idea was not found. Search for ideas again.")
    paper = state["papers"][idea["paper"] - 1]

    def work(state: Dict[str, Any]) -> Dict[str, Any]:
        done = apply_idea(run, idea, paper, LLMRouter(), lambda step: state.update(step=step))
        return {"applied": {**state.get("applied", {}), str(idea_id): done}}

    _in_background(run_id, "change", work)
    return {"ok": True}


if WEB_BUILD.is_dir():
    app.mount("/", StaticFiles(directory=WEB_BUILD, html=True), name="web")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    uvicorn.run(app, host=HOST, port=PORT)
