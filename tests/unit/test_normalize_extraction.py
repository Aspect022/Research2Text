"""The model's JSON does not always use the types we ask for."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from agents.method_extractor_agent import normalize_extraction
from schemas import MethodStruct


def test_objects_become_names():
    out = normalize_extraction({"datasets": [{"name": "WMT 2014", "task": "translation"}, "WSJ"]})
    assert out["datasets"] == ["WMT 2014", "WSJ"]


def test_numbers_are_read_from_text():
    training = normalize_extraction(
        {"training": {"epochs": "300 epochs", "learning_rate": "1e-4", "batch_size": "4,096"}}
    )["training"]
    assert (training["epochs"], training["learning_rate"], training["batch_size"]) == (300, 1e-4, 4096)


def test_steps_are_not_epochs():
    assert normalize_extraction({"training": {"epochs": "100,000 steps"}})["training"]["epochs"] is None


def test_result_always_fits_the_schema():
    messy = {
        "algorithm_name": {"name": "Transformer"},
        "equations": None,
        "inputs": "a sentence",
        "outputs": {"tokens": ["a", "b"]},
        "training": [],
        "architecture": {"hidden_dims": {"model": 512, "ff": "2048"}, "layer_types": "encoder"},
    }
    result = MethodStruct(**normalize_extraction(messy))
    assert result.algorithm_name == "Transformer"
    assert result.architecture.hidden_dims == [512, 2048]
    assert result.architecture.layer_types == ["encoder"]


def test_values_are_kept_when_the_model_adds_confidence():
    out = normalize_extraction({
        "datasets": {"value": ["WMT 2014"], "confidence": 0.9},
        "training": {"optimizer": {"value": "Adam", "confidence": 1}, "confidence": 0.8},
        "architecture": {"layer_types": [{"value": "encoder", "confidence": 0.7}]},
    })
    assert out["datasets"] == ["WMT 2014"]
    assert out["training"]["optimizer"] == "Adam"
    assert out["architecture"]["layer_types"] == ["encoder"]


def test_a_schedule_is_not_a_learning_rate():
    training = {"learning_rate": "d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)"}
    assert normalize_extraction({"training": training})["training"]["learning_rate"] is None
