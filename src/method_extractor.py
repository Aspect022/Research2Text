"""Find the parts of a paper that describe its method, and the training settings given elsewhere."""

import re
from dataclasses import dataclass, field
from typing import List, NamedTuple, Optional, Tuple

from config import MAX_METHOD_CHARS, MAX_SETTINGS_CHARS
from schemas import MethodStruct


# ── Headings ──────────────────────────────────────────

_NUMBER = re.compile(r"^(\d{1,2}|[IVX]{1,5})[.):]?$")
_NUMBERED_TITLE = re.compile(r"^(\d{1,2}|[IVX]{1,5})[.):]?\s+([A-Z].{2,90})$")
_SUBSECTION = re.compile(r"^(\d{1,2})\.\d{1,2}\.?(?:\s|$)|^[A-H]\.\s+[A-Z]")
_ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X",
          "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX"]

# Titles of sections that do not describe the method.
_OTHER = re.compile(
    r"introduction|related|background|literature|prior work|motivation|preliminar|experiment|evaluation|result|"
    r"comparison|comparative|benchmark|ablation|discussion|limitation|conclusion|future|summary|acknowledg|"
    r"declaration|contribution|funding|availability|\bdatasets?\b|analysis|findings|impact|ethic|abstract|keyword",
    re.I,
)
_METHOD = re.compile(
    r"method|approach|model|architecture|training|proposed|framework|algorithm|implementation|materials|"
    r"system|network|formulation|design|pipeline",
    re.I,
)
# These win over the list of other titles, as in "Materials, Datasets and Methods".
_SURELY_METHOD = re.compile(
    r"^(?:the |our )?(?:proposed )?(?:methods?|methodology|methodologies|approach)$|"
    r"^(?:materials?|data(?:sets?)?)\b.*\bmethod(?:s|ology)?$|^method(?:s|ology)? and materials?$",
    re.I,
)
_KNOWN = re.compile(
    r"^(?:abstract|introduction|background|related works?|literature (?:review|survey)|"
    r"(?:the |our )?(?:proposed )?(?:methods?|methodology|methodologies|approach|model|framework|architecture|system)|"
    r"(?:materials?|data(?:sets?)?) (?:and|&) methods?|methods? and materials?|model architecture|system (?:design|architecture)|"
    r"experiments?|experimental (?:setup|results?|settings?|evaluation)|evaluation|"
    r"results?(?: (?:and|&) (?:discussions?|analysis))?|discussions?|ablation stud(?:y|ies)|limitations?|"
    r"conclusions?(?: (?:and|&) .{3,30})?|future work|acknowledge?ments?)[:.]?$",
    re.I,
)
_REFERENCES = re.compile(r"^(?:\d{1,2}[.)]?\s+|[IVX]{1,5}\.\s+)?(?:references|bibliography|works cited)[:.]?$", re.I)
_APPENDIX = re.compile(r"^(?:appendix|appendices|supplementary|supplemental)\b|^A\.?\s+[A-Z][a-z]+(?: [A-Za-z]+){0,6}$", re.I)
_JOINING_WORDS = {"the", "of", "and", "with", "for", "other", "to", "a", "in", "by", "from", "state-of-the-art"}


class Heading(NamedTuple):
    line: int
    number: int
    title: str
    roman: bool = False


@dataclass
class MethodText:
    """What the language model gets to read, and how it was found."""
    sections: List[str] = field(default_factory=list)
    titles: List[str] = field(default_factory=list)
    settings: str = ""
    found_by: str = "nothing"  # "heading", "elimination" or "nothing"
    left_out: int = 0          # characters of the method that did not fit

    @property
    def score(self) -> float:
        if self.found_by == "nothing":
            return 0.2 if self.left_out else 0.6
        return 0.6 if self.left_out or self.found_by == "elimination" else 1.0

    @property
    def note(self) -> str:
        cut = f" {self.left_out:,} characters did not fit." if self.left_out else ""
        if self.found_by == "nothing":
            read = "only the start of the paper was read" if self.left_out else "the whole paper was read"
            return f"No method section was found, so {read}.{cut}"
        how = "Read from" if self.found_by == "heading" else "No section is called a method. Chosen by leaving out the others:"
        return f"{how} {'; '.join(self.titles)}.{cut}"

    @property
    def text(self) -> str:
        parts = ["\n\n".join(self.sections)]
        if self.left_out:
            parts.append(f"[{self.left_out:,} more characters were left out here.]")
        if self.settings:
            parts.append(
                "### Passages from other parts of the paper that may give training settings and sizes\n"
                "(Some describe baselines. Use only what belongs to the proposed method.)\n\n" + self.settings
            )
        return "\n\n".join(p for p in parts if p)


def _clean(line: str) -> str:
    """Tidy one line. Small capitals come out of a PDF as "M ETHODOLOGY"."""
    line = re.sub(r"\s+", " ", line).strip().strip("#*").strip()
    return re.sub(r"\b([A-Z]) ([A-Z]{2,})\b", r"\1\2", line) if line.upper() == line else line


def _is_title(title: str) -> bool:
    words = title.split()
    letters = sum(c.isalpha() for c in title)
    return (len(words) <= 14 and letters >= 3 and letters > 0.6 * len(title.replace(" ", ""))
            and not title.endswith((",", ";", "-")) and not (title.endswith(".") and len(words) > 6))


def _numbered_headings(lines: List[str]) -> List[Heading]:
    """Find headings numbered 1, 2, 3 or I, II, III.

    Table rows and lists have numbers too. So the best run of numbers that go up wins,
    and titles that papers often use count for more.
    """
    found: List[Heading] = []
    for i, line in enumerate(lines):
        match = _NUMBERED_TITLE.match(line)
        if match:
            title = match.group(2)
        else:
            match = _NUMBER.match(line)
            if not match or i + 1 >= len(lines) or not re.match(r"[A-Z].{2,90}$", lines[i + 1]):
                continue
            title = lines[i + 1]
        mark = match.group(1)
        number = int(mark) if mark.isdigit() else _ROMAN.index(mark) if mark in _ROMAN else 0
        if number and _is_title(title):
            found.append(Heading(i, number, title, not mark.isdigit()))

    subsections = [(i, int(m.group(1)) if m.group(1) else 0)
                   for i, line in enumerate(lines) for m in [_SUBSECTION.match(line)] if m]

    def weight(heading: Heading) -> float:
        score = 1.0
        title = heading.title.rstrip(":.")
        if _KNOWN.match(title) or _SURELY_METHOD.match(title):
            score += 3
        elif _OTHER.search(title) or _METHOD.search(title):
            score += 1
        if next((n for i, n in subsections if i > heading.line), None) == heading.number:
            score += 1.5  # "3.1" comes next, so this is section 3
        if title.upper() == title:
            score += 0.5
        return score

    # The best score of a run that ends at each heading, and the heading before it.
    best: List[Tuple[float, Optional[int]]] = []
    for k, heading in enumerate(found):
        score, before = (0.0 if heading.number == 1 else -2.0), None
        for j in range(k):
            step = heading.number - found[j].number
            if found[j].roman == heading.roman and step in (1, 2):
                value = best[j][0] - (step - 1) * 1.5  # one heading may be missing
                if value > score:
                    score, before = value, j
        best.append((score + weight(heading), before))

    chain: List[Heading] = []
    k = max(range(len(best)), key=lambda n: best[n][0]) if best else None
    while k is not None:
        chain.append(found[k])
        k = best[k][1]
    # A numbered list in the introduction is not a set of sections.
    usual = sum(bool(_KNOWN.match(h.title.rstrip(":."))) for h in chain)
    return chain[::-1] if usual >= 2 or (usual and len(chain) >= 4) else []


def _reads_like_prose(lines: List[str], start: int) -> bool:
    """False for a table header, where only short cells and numbers follow."""
    following = [line for line in lines[start: start + 14] if line][:8]
    sentences = sum(len(line) > 30 and sum(c.isalpha() or c == " " for c in line) > 0.75 * len(line) for line in following)
    return sentences >= max(1, min(3, len(following) // 2))


def _continues(before: str) -> bool:
    """True when the line before is the first half of a heading or of a sentence."""
    if not before or before[-1] in ".:!?)]" or not re.search(r"[a-z]", before):
        return False
    return bool(_NUMBERED_TITLE.match(before) or _SUBSECTION.match(before) or len(before) > 45
                or before.split()[-1].lower() in _JOINING_WORDS)


def _plain_headings(lines: List[str]) -> List[Heading]:
    """Find headings without numbers, such as "Methods"."""
    short = len(lines) < 40  # in notes, the lines after a heading can be short
    return [
        Heading(i, 0, line.rstrip(":."))
        for i, line in enumerate(lines)
        if line[:1].isupper() and _KNOWN.match(line) and not _continues(lines[i - 1] if i else "")
        and (short or line.endswith(":") or _reads_like_prose(lines, i + 1))
    ]


def _is_method(title: str) -> bool:
    title = title.rstrip(":.")
    # "Background and Model Formulation" describes the method too.
    title = re.sub(r"^(?:background|preliminar\w+|motivation|problem \w+|data(?:sets?)?)(?:,| and| &) ", "", title, flags=re.I)
    return bool(_SURELY_METHOD.match(title) or (_METHOD.search(title) and not _OTHER.search(title)))


def _split_references(lines: List[str]) -> Tuple[List[str], List[str]]:
    """Return the lines before the reference list, and the appendix after it."""
    marks = [i for i, line in enumerate(lines) if _REFERENCES.match(line)]
    if not marks:
        return lines, []
    start = marks[-1]
    after = next((i for i in range(start + 5, len(lines)) if _APPENDIX.match(lines[i])), len(lines))
    return lines[:start], lines[after:]


def _pick(headings: List[Heading], end: int) -> Tuple[List[Tuple[Heading, int, bool]], str]:
    """Choose the sections to read. The flag says whether the title names a method."""
    spans = [(h, headings[n + 1].line if n + 1 < len(headings) else end) for n, h in enumerate(headings)]
    # A section after the experiments rarely describes the method, unless its title says so.
    tested = next((h.line for h, _ in spans if re.search(r"experiment|result|evaluation", h.title, re.I)), end)
    chosen = []
    for heading, stop in spans:
        named = _is_method(heading.title)
        if named or (heading.line < tested and not _OTHER.search(heading.title)):
            chosen.append((heading, stop, named))
    how = "heading" if any(named for _, _, named in chosen) else "elimination" if chosen else "nothing"
    return chosen, how


# ── Training settings ─────────────────────────────────

_SETTINGS = [re.compile(words, re.I) for words in (
    r"optimi[sz]er|\badamw?\b|\bsgd\b|rmsprop|adagrad|l-bfgs",
    r"learning[- ]rates?",
    r"(?:batch|mini-?batch)(?:[- ]sizes?| of)",
    r"\bepochs?\b|\biterations\b|training steps",
    r"\b(?:loss|objective)\b",
    r"weight decay|momentum|β|dropout",
    r"warm-?up|cosine|annealing|schedul|halved|decayed",
    r"hidden (?:dim|size|unit)|embedding dim|channel (?:dim|number|width)|"
    r"number of (?:\w+ )?(?:layers|heads|blocks|channels)|(?:layers|heads|blocks) (?:is|are|to)\b",
    r"implementation details|hyper-?parameters?|training (?:details|setup|settings|protocol|configuration)|"
    r"default (?:value|setting)s?|(?:is|are|was|were) set to|we set\b",
)]


_CAPTION = re.compile(r"(?:table|fig(?:ure|\.)?)\s*[A-Z]?\.?(?:\d+|[IVX]+)\b", re.IGNORECASE)
_SETTINGS_TABLE = re.compile(r"hyper-?\s?parameter|(?:training|parameter|experimental|implementation|model) (?:setting|configuration|detail)", re.IGNORECASE)


def _settings_tables(lines: List[str]) -> List[List[int]]:
    """Tables of settings. Their rows are names and bare numbers, so they must be kept whole."""
    captions = [i for i, line in enumerate(lines) if _CAPTION.match(line)]
    tables = []
    for i, following in zip(captions, captions[1:] + [len(lines)]):
        if lines[i].lower().startswith("table") and _SETTINGS_TABLE.search(" ".join(lines[i: i + 3])):
            tables.append([i, min(following, i + 80)])
    return tables


def find_settings(lines: List[str], limit: int = MAX_SETTINGS_CHARS) -> str:
    """Return the passages that say most about training settings, in reading order."""
    chosen, used = [], 0
    hits = [{n for n, words in enumerate(_SETTINGS) if words.search(line)} for line in lines]
    for start, end in _settings_tables(lines):
        passage = "\n".join(line for line in lines[start:end] if line)
        if re.search(r"\d", passage[10:]) and used + len(passage) <= limit // 2:
            chosen.append((start, passage))
            used += len(passage) + 10
            hits[start:end] = [set()] * (end - start)

    windows: List[List[int]] = []
    for i, hit in enumerate(hits):
        if not hit:
            continue
        start, end = max(0, i - 3), min(len(lines), i + 5)
        if windows and start <= windows[-1][1]:
            if end - windows[-1][0] <= 30:
                windows[-1][1] = end
                continue
            start = windows[-1][1]
        if start < end:
            windows.append([start, end])

    ranked = []
    for start, end in windows:
        passage = "\n".join(line for line in lines[start:end] if line)
        kinds = set().union(*hits[start:end])
        if len(kinds) > 1 and re.search(r"\d", passage):
            ranked.append((len(kinds) + len(kinds & {0, 1}), start, passage))

    for _, start, passage in sorted(ranked, key=lambda r: (-r[0], r[1])):
        if used + len(passage) <= limit:
            chosen.append((start, passage))
            used += len(passage) + 10
    return "\n\n[...]\n\n".join(passage for _, passage in sorted(chosen))


# ── Choosing what to read ─────────────────────────────

def read_method(text: str, max_chars: int = MAX_METHOD_CHARS) -> MethodText:
    """Choose what the language model reads: the method, and the settings given elsewhere."""
    lines = [_clean(line) for line in text.split("\n")]
    body, appendix = _split_references(lines)

    chosen, found_by = _pick(_numbered_headings(body), len(body))
    if found_by == "nothing":
        chosen, found_by = _pick(_plain_headings(body), len(body))

    result = MethodText(found_by=found_by)
    if not chosen:
        whole = "\n".join(body).strip()
        result.sections = [whole[:max_chars]]
        result.left_out = max(0, len(whole) - max_chars)
        result.settings = find_settings(body[len(whole[:max_chars].split("\n")):] + appendix)
        return result

    parts = [(heading, end, "\n".join(body[heading.line:end]).strip(), named) for heading, end, named in chosen]
    # Sections that only might belong to the method make room first.
    while sum(len(p[2]) for p in parts) > max_chars and any(p[3] for p in parts) and not all(p[3] for p in parts):
        parts.remove(next(p for p in reversed(parts) if not p[3]))

    room = max_chars
    inside = set()
    for heading, end, section, _ in parts:
        if len(section) > room:
            cut = max(0, section.rfind("\n", 0, room))
            result.left_out += len(section) - cut
            section = section[:cut]
        if section:
            result.sections.append(section)
            result.titles.append(heading.title)
            inside.update(range(heading.line, end))
        room -= len(section)
    result.settings = find_settings([line for i, line in enumerate(body) if i not in inside] + appendix)
    return result


def find_method_sections(text: str) -> List[str]:
    """Return the sections that describe the method, or an empty list when none was found."""
    found = read_method(text)
    return found.sections if found.found_by != "nothing" else []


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


