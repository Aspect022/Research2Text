"""
Local API for the website in `web/`.

    python src/api.py

It writes and runs AI-generated code on this computer, so it only listens on
127.0.0.1 and refuses requests from other websites. Do not put it on a public server.
"""

import logging
import os
import re
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Dict

import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent))

from agents.orchestrator import Orchestrator
from llm_router import LLM_PROVIDER, LLMRouter
from paper_questions import MAX_QUESTION_CHARS, answer_question
from run_summary import summarize_run, summarize_steps

HOST, PORT = "127.0.0.1", int(os.getenv("PORT", "8000"))
MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_SAVED_RUNS = 20
WEB_BUILD = Path(__file__).resolve().parents[1] / "web" / "dist"
_LOCAL_HOST = re.compile(r"^(localhost|127\.0\.0\.1)(:\d+)?$")

logger = logging.getLogger(__name__)
app = FastAPI(title="Research2Text")
runs: Dict[str, Dict[str, Any]] = {}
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
        run["text"] = ((result["stages"].get("ingestion") or {}).get("data") or {}).get("text") or ""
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


@app.post("/api/runs", status_code=202)
def start_run(file: UploadFile = File(...)):
    content = file.file.read(MAX_PDF_BYTES + 1)
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(413, "This PDF is larger than 25 MB.")
    if not content.startswith(b"%PDF"):
        raise HTTPException(415, "This file is not a PDF.")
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


@app.post("/api/runs/{run_id}/ask")
def ask(run_id: str, body: Question):
    run = runs.get(run_id)
    if not run:
        raise HTTPException(404, "This paper is no longer open. Upload it again to ask about it.")
    if not run.get("text"):
        raise HTTPException(409, "There is no text from this paper to answer from.")
    try:
        return answer_question(run["text"], body.question.strip(), LLMRouter())
    except RuntimeError as exc:
        raise HTTPException(502, str(exc))


if WEB_BUILD.is_dir():
    app.mount("/", StaticFiles(directory=WEB_BUILD, html=True), name="web")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    uvicorn.run(app, host=HOST, port=PORT)
