"""The request for code must not pass our own settings off as the paper's."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

import code_generator
from schemas import MethodStruct, TrainingConfig


@pytest.fixture
def prompt(monkeypatch):
    sent = {}

    class Router:
        def chat(self, messages, **_):
            sent["text"] = messages[-1]["content"]
            return '[{"path": "model.py", "content": "x = 1"}]'

    monkeypatch.setattr(code_generator, "LLMRouter", Router)

    def ask(**training):
        code_generator.generate_code(MethodStruct(algorithm_name="SVM", training=TrainingConfig(**training)))
        return sent["text"]

    return ask


def test_missing_settings_are_marked(prompt):
    text = prompt()
    assert "Optimizer: not stated in the paper, use Adam" in text
    assert "Batch size: not stated in the paper, use 32" in text


def test_stated_settings_are_passed_on(prompt):
    text = prompt(optimizer="SGD")
    assert "Optimizer: SGD" in text
    assert "use Adam" not in text
