"""Finding the method sections of a paper from its plain text."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from method_extractor import find_method_sections, read_method

PAPER = """1
Introduction
Words.
3
Rows in a table
2 Model Architecture
The encoder has six layers.
3
Training
We use Adam.
4 Results
It works.
References
[1] Someone. Model things.
"""
PROSE = "This sentence is ordinary text that fills one line of a paper.\n" * 6


def test_finds_numbered_sections_only():
    sections = find_method_sections(PAPER)
    assert len(sections) == 2
    assert any("six layers" in s for s in sections)
    assert not any("It works" in s for s in sections)
    assert not any("Someone" in s for s in sections)


def test_plain_methods_heading():
    assert "We do this" in find_method_sections("Abstract\nHi\nMethods\nWe do this\nReferences\n[1]")[0]


def test_no_method_section():
    assert find_method_sections("Just a paragraph of text.") == []


def test_roman_numerals_and_small_capitals():
    text = f"I. I NTRODUCTION\n{PROSE}II. R ELATED WORK\n{PROSE}III. M ETHODOLOGY\nWe add two gates.\n{PROSE}" \
           f"IV. E XPERIMENTS\n{PROSE}V. C ONCLUSION\n{PROSE}"
    found = read_method(text)
    assert found.titles == ["METHODOLOGY"]
    assert "two gates" in found.text and found.score == 1.0


def test_a_results_heading_and_a_table_header_are_not_the_method():
    """Both of these were once read in place of the method."""
    text = f"I. INTRODUCTION\n{PROSE}II. METHODS\nThe real method.\n{PROSE}III. RESULTS\n" \
           f"Comparison with the State-of-the-Art\nMethods\n{PROSE}Method\nF1\nIoU\nOurs\n92.3\n85.1\nIV. CONCLUSION\n{PROSE}"
    assert [s.split("\n")[1] for s in find_method_sections(text)] == ["The real method."]
    unnumbered = f"Introduction\n{PROSE}Method\nF1\nIoU\nOurs\n92.3\n85.1\n88.0\n71.2\nResults\n{PROSE}" * 2
    assert find_method_sections(unnumbered) == []


def test_a_section_named_after_the_model():
    text = f"1 Introduction\n{PROSE}2 Related Work\n{PROSE}3 TinyNet\nIt has 30 parameters.\n{PROSE}4 Experiments\n{PROSE}5 Conclusion\n"
    found = read_method(text)
    assert found.found_by == "elimination" and found.titles == ["TinyNet"]
    assert 0.5 <= found.score < 1


def test_a_list_in_the_introduction_is_not_a_set_of_sections():
    items = "1. A careful study of earlier work on this problem\n2. An open source release of everything\n3. A new kind of layer for this task\n"
    assert find_method_sections(f"Introduction\n{PROSE}{items}{PROSE}Materials and Methods\nReal.\n{PROSE}Results\n{PROSE}")[0].startswith("Materials and Methods\nReal.")


def test_settings_come_from_the_experiments_and_the_appendix():
    text = f"1 Introduction\n{PROSE}2 Method\nA layer.\n{PROSE}3 Experiments\n{PROSE}We use AdamW with a learning rate of 2×10−4\nand batch size 16.\n" \
           f"{PROSE * 3}4 Conclusion\n{PROSE}References\n[1] One.\n[2] Two.\n[3] Three.\n[4] Four.\nAppendix A\n{PROSE}The learning rate has a warm-up of 500 iterations.\n{PROSE}"
    settings = read_method(text).settings
    assert "2×10−4" in settings and "500 iterations" in settings
    assert "One." not in settings


def test_a_table_of_settings_is_kept_whole():
    """Its rows are single words and bare numbers, which say nothing on their own."""
    table = "Table 7\nList of hyperparameters used in the new method.\nName\nValue\nalpha\n0.35\nfloor\n0.0125\n" + "item\n9\n" * 12
    text = f"1 Introduction\n{PROSE}2 Method\nA layer.\n{PROSE}3 Experiments\n{PROSE}4 Conclusion\n{PROSE}References\n[1] One.\n[2] Two.\n[3] Three.\n[4] Four.\nAppendix A\n{PROSE}{table}Table 8\nResults on ten datasets\n77.7\n"
    settings = read_method(text).settings
    assert "0.0125" in settings and settings.count("item") == 12
    assert "77.7" not in settings


def test_long_text_is_cut_and_the_cut_is_reported():
    text = f"1 Introduction\n{PROSE}2 Method\n{PROSE * 40}3 Results\n{PROSE}4 Conclusion\n"
    found = read_method(text, max_chars=2000)
    assert found.left_out > 0 and "left out" in found.text and "did not fit" in found.note
    assert found.score < 1 and sum(map(len, found.sections)) <= 2000


def test_a_missing_method_section_is_reported():
    found = read_method(PROSE * 50, max_chars=1000)
    assert found.found_by == "nothing" and found.score < 0.5
    assert "No method section was found" in found.note
