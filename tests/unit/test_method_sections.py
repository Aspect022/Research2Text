"""Finding the method sections of a paper from its plain text."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from method_extractor import find_method_sections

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
