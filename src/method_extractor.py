import re
from typing import List

from schemas import MethodStruct


# A numbered heading, such as "3 Model Architecture" or "3.2\\nAttention", on one or two lines.
_HEADING = re.compile(r"(?m)^[ \t]*(\d{1,2})((?:\.\d{1,2})*)\.?[ \t]*\n?[ \t]*([A-Z][^\n]{2,80})$")
_PLAIN_HEADING = re.compile(r"(?mi)^[ \t]*(methods?|methodolog(?:y|ies)|materials? and methods)\b[^\n]{0,40}$")
_METHOD_TITLE = re.compile(
    r"method|approach|model|architecture|training|proposed|framework|implementation|materials|system design",
    re.I,
)


def find_method_sections(text: str) -> List[str]:
    """Return the sections that describe the method, without the reference list."""
    references = list(re.finditer(r"(?mi)^[ \t]*(?:references|bibliography)[ \t]*$", text))
    body = text[: references[-1].start()] if references else text

    # Keep headings whose numbers go up one at a time, so table rows are not mistaken for headings.
    headings = []
    expected = 1
    for match in _HEADING.finditer(body):
        if not match.group(2) and int(match.group(1)) == expected:
            headings.append((match.start(), match.group(3)))
            expected += 1

    sections: List[str] = []
    for i, (start, title) in enumerate(headings):
        end = headings[i + 1][0] if i + 1 < len(headings) else len(body)
        if _METHOD_TITLE.search(title):
            sections.append(body[start:end].strip())
    if sections:
        return sections

    plain = _PLAIN_HEADING.search(body)
    return [body[plain.start():].strip()] if plain else []


def extract_method_entities(method_text: str) -> MethodStruct:
    # Placeholder heuristic before LLM integration
    algo = None
    datasets: List[str] = []
    equations: List[str] = []

    # crude finds
    if "transformer" in method_text.lower():
        algo = "Transformer"
    if re.search(r"cifar[- ]?10", method_text, flags=re.I):
        datasets.append("CIFAR-10")
    if re.search(r"cora", method_text, flags=re.I):
        datasets.append("Cora")
    for m in re.finditer(r"\bQK\^?T\b|softmax|cross[- ]entropy", method_text, flags=re.I):
        equations.append(m.group(0))

    return MethodStruct(
        algorithm_name=algo,
        equations=equations,
        datasets=datasets,
    )


