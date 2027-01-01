import pytest

from paper_questions import PASSAGE_CHARS, answer_question, checked_quote, find_passages, split_passages

FILLER = "Images are shown to the network in random order. " * 120
PAPER = ("We present a residual learning framework. " + FILLER
         + "We use SGD with a mini-batch size of 256. The learn-\ning rate starts from 0.1. " + FILLER)


class Router:
    def __init__(self, reply):
        self.reply = reply

    def chat_json(self, role, messages):
        self.sent = messages[-1]["content"]
        return self.reply


def test_finds_the_passage_that_holds_the_answer():
    found = find_passages(PAPER, "What mini-batch size did they use?", count=2)
    assert len(found) == 2
    assert "residual learning" in found[0]
    assert "256" in found[1]


def test_passages_stay_short_and_keep_all_text():
    passages = split_passages(PAPER + "x" * 3000)
    assert max(map(len, passages)) <= PASSAGE_CHARS + 1
    assert sum(p.count("x") for p in passages) >= 3000
    assert find_passages("", "Anything?") == []


def test_keeps_a_quote_only_when_the_paper_says_it():
    assert checked_quote("The learning rate starts from 0.1.", PAPER)
    assert checked_quote("The learning rate starts from 0.5.", PAPER) is None
    assert checked_quote("We", PAPER) is None
    assert checked_quote(None, PAPER) is None


PAPERS = [{"title": "ResNet", "text": PAPER}]


def test_answers_with_a_checked_quote():
    router = Router({"found": True, "answer": "256 images.", "quotes": [{"paper": 1, "quote": "We use SGD with a mini-batch size of 256."}]})
    result = answer_question(PAPERS, "What was the batch size?", router)
    assert result["found"]
    assert result["quotes"] == [{"paper": "ResNet", "quote": "We use SGD with a mini-batch size of 256."}]
    assert "256" in router.sent


def test_says_when_the_paper_has_no_answer():
    reply = {"found": False, "answer": "The paper does not say.", "quotes": [{"paper": 1, "quote": "We use SGD with a mini-batch size of 256."}]}
    result = answer_question(PAPERS, "Who won?", Router(reply))
    assert not result["found"] and result["quotes"] == []


@pytest.mark.parametrize("reply", [{}, [], {"answer": ""}, {"answer": 5}])
def test_reports_an_empty_reply(reply):
    with pytest.raises(RuntimeError):
        answer_question(PAPERS, "Why?", Router(reply))


def test_how_well_finds_the_results():
    filler = "The images of every leaf were resized and the background was removed before any other step. " * 12
    text = (filler + "\n\n") * 12 + "The classifier reached an accuracy of 72.27 % on the held-out test set.\n\n" + (filler + "\n\n") * 12
    assert any("72.27" in p for p in find_passages(text, "How well did it do?", 4))


def test_the_abstract_is_always_sent():
    text = "A long title. " + "Names and addresses. " * 45 + "Abstract. We reach 91 %. " + "Other words here. " * 600
    assert any("91 %" in p for p in find_passages(text, "Who paid for it?", 3))
