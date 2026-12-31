"""
Run one paper and save the result as an example the website can show without a server.

    python src/save_example.py paper.pdf --id transformer --title "..." --authors "..." --year 2017 --url https://arxiv.org/abs/...
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from agents.orchestrator import Orchestrator
from run_summary import summarize_run

EXAMPLES = Path(__file__).resolve().parents[1] / "web" / "public" / "examples"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdf", type=Path)
    for name in ("id", "title", "authors", "year", "url"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    events = []
    result = Orchestrator(on_event=events.append).process_paper(pdf_path=args.pdf, paper_base=args.id)
    paper = {k: getattr(args, k) for k in ("title", "authors", "year", "url")}
    EXAMPLES.mkdir(parents=True, exist_ok=True)
    target = EXAMPLES / f"{args.id}.json"
    summary = summarize_run(result, events, paper)
    target.write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Saved {target} (code ran: {summary['test']['passed']}, tries: {summary['test']['attempts']})")


if __name__ == "__main__":
    main()
