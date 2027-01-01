"""Confidence must fall when the text that was read is the wrong text."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

import code_generator
from agents.base import AgentMessage
from agents.method_extractor_agent import MethodExtractorAgent
from schemas import ConfidenceScore, MethodStruct

PROSE = "This sentence is ordinary text that fills one line of a paper.\n" * 6
TEXT = f"1 Introduction\n{PROSE}2 Method\nGateNet has one gate.\n{PROSE}3 Experiments\nWe train with Adam, a learning rate of 2×10−4\nand a batch size of 16 on 32 images.\n4 Conclusion\n"


@pytest.fixture
def agent(monkeypatch):
    agent = MethodExtractorAgent()
    agent.read = []
    monkeypatch.setattr(agent._router, "chat_json", lambda role, messages, temperature: agent.read.append(messages[0]["content"]) or {
        "algorithm_name": "GateNet", "training": {"optimizer": "Adam", "learning_rate": 2e-4, "batch_size": 32}})
    return agent


def extract(agent, text):
    response = agent.process(AgentMessage(agent_id="t", message_type="request", payload={"text": text}))
    assert response.success, response.error
    return response.data


def test_the_model_reads_the_method_and_the_settings(agent):
    data = extract(agent, TEXT)
    for read in (agent.read[0], data["method_text"]):
        assert "one gate" in read and "2×10−4" in read
    assert data["overall_confidence"] > 0.8


def test_right_names_from_an_unknown_place_are_not_trusted(agent):
    data = extract(agent, ("GateNet and Adam. " + PROSE) * 400)
    assert data["overall_confidence"] <= 0.2
    assert "method_text" in data["low_confidence_fields"]


def test_a_number_must_stand_near_its_name(agent):
    confidence = extract(agent, TEXT + PROSE * 3 + "There were 64 people.")["method_struct"]["confidence"]
    assert confidence["training.learning_rate"]["score"] == 1.0
    far = agent._score_training_param("batch_size", 64, TEXT + PROSE * 3 + "There were 64 people.")
    assert far[0] < 0.5


def test_the_code_writer_is_told(monkeypatch):
    sent = []
    monkeypatch.setattr(code_generator.LLMRouter, "chat", lambda self, **k: sent.append(k["messages"][1]["content"]) or "")
    method = MethodStruct(algorithm_name="X", confidence={"method_text": ConfidenceScore(score=0.2, evidence="No method section was found.")})
    code_generator.generate_code(method, paper_text="a" * 40000 + "THE END")
    assert "No method section was found." in sent[0] and "THE END" in sent[0]
    assert "assume 0.001 and say so" in sent[0]
