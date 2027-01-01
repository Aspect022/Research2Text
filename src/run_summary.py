"""Turn the orchestrator's full result into the small JSON file the website shows."""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

# The order the agents run in, and what each one does, in plain words.
AGENTS = [
    ("ingest", "Read the PDF"),
    ("vision", "Look at figures and tables"),
    ("chunking", "Split the text"),
    ("method_extractor", "Find the method"),
    ("equation", "Read the equations"),
    ("dataset_loader", "Match the datasets"),
    ("code_architect", "Write the code"),
    ("graph_builder", "Map what was found"),
    ("validator", "Run and repair the code"),
]

FILE_ORDER = {"model.py": 0, "train.py": 1, "utils.py": 2, "requirements.txt": 10}



def hide_paths(text: str) -> str:
    """Take the temporary folder and the home folder out of what the code printed."""
    text = re.sub(r"[^\s\"']*r2t_(?:sandbox|docker)_\w+[\\/]", "", text)
    return text.replace(str(Path.home()), "~")


def sort_files(files: List[Dict[str, str]]) -> List[Dict[str, str]]:
    return sorted(files, key=lambda f: FILE_ORDER.get(f["path"], 9))


def summarize_steps(events: List[Dict[str, Any]], finished: bool = False) -> List[Dict[str, Any]]:
    """One row per agent. Agents that run several times get their times added up."""
    steps = []
    for agent, label in AGENTS:
        mine = [e for e in events if e["agent"] == agent]
        ended = [e for e in mine if e["state"] != "running"]
        if not mine:
            state = "skipped" if finished else "waiting"
        elif mine[-1]["state"] == "running":
            state = "running"
        else:
            state = "failed" if all(e["state"] == "failed" for e in ended) else "done"
        steps.append({
            "id": agent,
            "label": label,
            "state": state,
            "seconds": round(sum(e.get("seconds") or 0 for e in ended), 2),
        })
    return steps


def summarize_run(result: Dict[str, Any], events: List[Dict[str, Any]],
                  paper: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    stages = result.get("stages", {})

    def data(stage: str) -> Dict[str, Any]:
        return (stages.get(stage) or {}).get("data") or {}

    method = dict(data("method_extraction").get("method_struct") or {})
    confidence = method.pop("confidence", {}) or {}
    code = data("code_generation")
    execution = data("validation").get("execution") or {}
    ingestion = data("ingestion")

    return {
        "paper": paper or {"title": method.get("algorithm_name") or result.get("paper_base")},
        "steps": summarize_steps(events, finished=True),
        "read": {
            "characters": len(ingestion.get("text") or ""),
            "images": len(ingestion.get("images") or []),
            "tables": len(ingestion.get("tables") or []),
            "chunks": data("chunking").get("chunk_count", 0),
        },
        "method": method,
        "confidence": confidence,
        "equations": [
            {"text": e["data"].get("normalized"), "sympy": e["data"].get("sympy")}
            for e in stages.get("equations", []) if e.get("success")
        ],
        "graph": {k: data("knowledge_graph").get(k, []) for k in ("nodes", "edges")},
        "files": sort_files(code.get("files", [])),
        "fromTemplate": bool(code.get("from_template")),
        "test": {
            "ran": bool(execution),
            "passed": bool(execution.get("success")),
            "attempts": execution.get("attempts", 0),
            "entry": execution.get("entry_point"),
            "output": hide_paths(execution.get("stdout") or ""),
            "failures": [hide_paths(f) for f in execution.get("failures", [])],
        },
        "errors": result.get("errors", []),
    }
