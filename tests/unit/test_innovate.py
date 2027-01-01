"""Ideas from newer papers, the change to the code, and the comparison of the two runs."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

import innovate
from paper_questions import answer_question

RUN = {
    "paper": {"title": "Old Paper", "year": "2017"},
    "method": {"algorithm_name": "Net"},
    "files": [
        {"path": "model.py", "content": "x = 1\n"},
        {"path": "train.py", "content": "from model import x\nprint(f'Parameters: 1,000')\nprint(f'Best validation loss: {2 / x}')\n"},
    ],
}


def found(title, **extra):
    return SimpleNamespace(**{"title": title, "authors": ["A"], "year": 2021, "url": "http://arxiv.org/abs/1",
                              "source": "arxiv", "abstract": "About it.", **extra})


class Search:
    def search(self, query, max_results, year_from):
        assert year_from == 2017
        return [found("Old  paper"), found(f"New {query}"), found("No abstract", abstract=None)]


class Router:
    def __init__(self, ideas=None, code=None):
        self.replies = [{"queries": ["one", "two"]}, {"ideas": ideas}]
        self.code = code

    def chat_json(self, role, messages):
        return self.replies.pop(0)

    def chat(self, role, messages):
        return self.code


def idea(**extra):
    return {"title": "T", "what": "W", "why": "Y", "paper": 1, "files": ["model.py", "other.py"], **extra}


def test_ideas_rest_on_papers_that_were_found():
    result = innovate.suggest_ideas(RUN, Router([idea(), idea(paper=9), idea(why="")]), Search())
    assert [p["title"] for p in result["papers"]] == ["New one", "New two"]  # not the paper itself
    assert result["papers"][0]["url"].startswith("https://")
    assert [i["paper"] for i in result["ideas"]] == [1]
    assert result["ideas"][0]["files"] == ["model.py"]


def test_no_idea_without_a_paper():
    with pytest.raises(RuntimeError):
        innovate.suggest_ideas(RUN, Router([idea(paper=7)]), Search())


def test_change_runs_both_versions_and_compares_them():
    code = json.dumps([{"path": "model.py", "content": "x = 2\n"}, {"path": "../evil.py", "content": "boom"}])
    steps = []
    done = innovate.apply_idea(RUN, {"id": 1, **idea()}, {"title": "New", "year": 2021}, Router(code=code), steps.append)
    assert steps == ["change", "before", "after"]
    assert done["test"]["passed"]
    assert [f["path"] for f in done["files"]] == ["model.py", "train.py"]
    assert done["changes"] == [{"path": "model.py", "added": 1, "removed": 1, "lines": ["@@ -1 +1 @@", "-x = 1", "+x = 2"]}]
    assert done["compare"] == [
        {"name": "Best validation loss", "before": 2.0, "after": 1.0, "better": True},
        {"name": "Parameters", "before": 1000.0, "after": 1000.0, "better": None},
    ]


def test_an_unchanged_answer_is_refused():
    with pytest.raises(RuntimeError):
        innovate.apply_idea(RUN, {"id": 1, **idea()}, {"title": "New", "year": 2021}, Router(code="Sorry, no."))


def test_reads_what_real_runs_print():
    output = ("Parameters: 167,936\nEpoch 3/3 | Train Loss: 1.2036 Acc: 81.99% | Val Loss: 1.0910 Acc: 86.61%\n"
              "BLEU 73.08 | exact match 45.0%\nTraining complete. Best validation loss: 1.0910")
    assert innovate.read_measures(output) == {"Best validation loss": 1.091, "Validation accuracy": 86.61,
                                              "Exact match": 45.0, "BLEU": 73.08, "Parameters": 167936.0}


def test_quotes_are_checked_against_the_right_paper():
    papers = [{"title": "A", "text": "Model A uses a batch size of 32 images."}, {"title": "B", "text": "Model B uses a batch size of 64 images."}]

    class Reply:
        def chat_json(self, role, messages):
            assert "[Paper 1: A]" in messages[1]["content"] and "[Paper 2: B]" in messages[1]["content"]
            return {"found": True, "answer": "A uses 32, B uses 64.", "quotes": [
                {"paper": 1, "quote": "uses a batch size of 32 images"},
                {"paper": 1, "quote": "uses a batch size of 64 images"},  # said by B, not A
                {"paper": 5, "quote": "uses a batch size of 64 images"},
            ]}

    reply = answer_question(papers, "What batch size?", Reply())
    assert reply["quotes"] == [{"paper": "A", "quote": "uses a batch size of 32 images"}]
