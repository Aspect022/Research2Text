"""Turn the LaTeX of an equation into SymPy.

The text comes from a PDF and a language model, so it must never reach sympy.sympify or
parse_expr, which run it as Python code. This parser only builds SymPy objects. It is strict:
when it meets something it does not know, it gives up instead of guessing.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

_TOKEN = re.compile(r"\s*(?:(\\[A-Za-z]+|\\[|{}])|(\d+(?:\.\d+)?|\.\d+)|([A-Za-z]+)|(.))", re.S)

_GREEK = set(
    "alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi rho varrho "
    "sigma tau upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega ell".split()
)
_ACCENTS = {"hat": "hat", "widehat": "hat", "tilde": "tilde", "widetilde": "tilde", "bar": "bar", "overline": "bar",
            "dot": "dot", "ddot": "ddot", "vec": "vec"}
_FONTS = {"mathbf", "boldsymbol", "bm", "mathcal", "mathbb", "mathfrak", "mathsf", "mathit"}
_TEXT = {"mathrm", "text", "operatorname", "textrm", "textit", "textbf", "texttt"}
_SPACING = {"left", "right", "big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr", "quad", "qquad",
            "displaystyle", "limits", "nolimits", "middle"}
_FUNCTIONS = {"sin", "cos", "tan", "sinh", "cosh", "tanh", "exp", "log", "ln", "max", "min", "arg", "argmax", "argmin", "det", "Pr"}
_TIMES = {"cdot", "times", "ast"}
_ELEMENTWISE = {"odot": "hadamard", "circ": "hadamard", "otimes": "kron", "oplus": "oplus", "star": "star"}
_CLOSING = {"(": ")", "[": "]", "\\{": "\\}"}
_BINARY = {"+", "-", "=", "<", ">", "|", "\\|"}
_ORDERED = re.compile(r"\\(?:top|intercal)\b|\^\s*\{?\s*T\b|(?<![A-Za-z\\])[AKQVWUX](?![A-Za-z])")
_SCALARS = set("dnNeijkts")
_USUALLY_FUNCTIONS = {"f", "g", "F", "G", "H", "sigma", "phi", "psi", "Phi", "Psi", "varphi", "rho"}


class _CannotRead(ValueError):
    pass


def normalize_equation_strings(equations: List[str]) -> List[str]:
    return [e.strip() for e in equations if e and e.strip()]


def _tidy(text: str) -> str:
    text = re.sub(r"\\(?:tag|label)\{[^}]*\}|\\begin\{(?:equation|align|aligned|gather)\*?\}|\\end\{(?:equation|align|aligned|gather)\*?\}", " ", text)
    text = re.sub(r"\\[,;:! ]|~|&", " ", text)
    text = re.sub(r"\\[lr]Vert\b", r"\\|", re.sub(r"\\[lr]vert\b", "|", text))
    for sign, name in (("−", "-"), ("·", r"\cdot "), ("×", r"\times "), ("⊙", r"\odot "), ("√", r"\sqrt "), ("‖", r"\|"), ("**", "^")):
        text = text.replace(sign, name)
    text = re.sub(r"\\Delta\s*([a-z])(?![A-Za-z])", r"\\mathrm{\\Delta \1}", text)  # a step in t, not Delta times t
    return text.strip().strip("$").strip().rstrip(".,;").strip()


class _Parser:
    def __init__(self, text: str):
        import sympy
        self.sp = sympy
        self.tokens = []
        for match in _TOKEN.finditer(text):
            token = match.group(0).strip()
            if token and token.lstrip("\\") not in _SPACING or token and not token.startswith("\\"):
                self.tokens.append(token)
        self.at = 0
        self.operations = 0
        self.words = 0
        self.symbols = 0
        self.parts: Dict[Any, Tuple[str, str, str]] = {}  # symbol -> (base, subscript, superscript)
        self.labels: Dict[str, str] = {}  # function -> its subscript and superscript
        # With matrices, the order of a product matters.
        self.ordered = bool(_ORDERED.search(text))
        # If "e_s" or "e^t_s" occurs, "e" is a variable and not Euler's number.
        self.e_is_a_variable = bool(re.search(r"(?<![A-Za-z\\])e\s*(?:\^\s*(?:\w|\{[^{}]*\})\s*)?_", text))

    # ── Reading tokens ──

    def peek(self, ahead: int = 0) -> str:
        return self.tokens[self.at + ahead] if self.at + ahead < len(self.tokens) else ""

    def take(self, expected: Optional[str] = None) -> str:
        token = self.peek()
        if not token or (expected and token != expected):
            raise _CannotRead(f"expected {expected or 'more'}, found {token or 'the end'}")
        self.at += 1
        return token

    def raw_group(self) -> str:
        """Read {...} or one token as plain text, for labels."""
        if self.peek() != "{":
            return self.take().lstrip("\\")
        depth, out = 0, []
        while True:
            token = self.take()
            depth += (token == "{") - (token == "}")
            if depth == 0:
                break
            word = token.lstrip("\\")
            if token not in "{}" and word not in _TEXT | _FONTS:
                out.append({"prime": "'", "in": " in "}.get(word, word))
        return "".join(out).strip()

    def group(self) -> Any:
        """Read {...} or one atom as an expression."""
        if self.peek() != "{":
            return self.atom()
        self.take("{")
        value = self.sum()
        self.take("}")
        return value

    # ── Grammar ──

    def relation(self) -> Any:
        left = self.sum()
        names = {"=": "Eq", "\\approx": None, "<": "Lt", ">": "Gt", "\\leq": "Le", "\\le": "Le", "\\geq": "Ge", "\\ge": "Ge", ":": "Eq", "\\triangleq": "Eq"}
        sides = [left]
        name = None
        while self.peek() in names:
            token = self.take()
            if token == ":":
                self.take("=")
            if names[token] is None or (name and names[token] != "Eq"):
                raise _CannotRead(token)
            name = names[token]
            sides.append(self.sum())
        if self.at != len(self.tokens):
            raise _CannotRead(self.peek())
        if name is None:
            return left
        self.operations += 1
        # In "a = b = c" the last form is the one to calculate.
        return getattr(self.sp, name)(sides[0], sides[-1], evaluate=False)

    def sum(self) -> Any:
        negative = self.peek() == "-"
        if self.peek() in ("-", "+"):
            self.take()
        value = self.product()
        value = -value if negative else value
        while self.peek() in ("+", "-"):
            sign = self.take()
            term = self.product()
            value = value + term if sign == "+" else value - term
            self.operations += 1
        return value

    def product(self) -> Any:
        value = self.power()
        while True:
            token = self.peek()
            name = token.lstrip("\\")
            if token in ("*", "/") or (token.startswith("\\") and name in _TIMES):
                self.take()
                right = self.power()
                value = value / right if token == "/" else value * right
            elif token in ("\\bmod", "\\mod"):
                self.take()
                value = self.sp.Mod(value, self.power(), evaluate=False)
            elif token.startswith("\\") and name in _ELEMENTWISE:
                self.take()
                value = self.sp.Function(_ELEMENTWISE[name])(value, self.power())
            elif self.starts_atom(token):
                before = self.words, self.symbols
                value = value * self.power()
                if self.words > before[0] and before[0]:
                    raise _CannotRead("words, not a formula")
            else:
                return value
            self.operations += 1

    def starts_atom(self, token: str) -> bool:
        if not token or token in ")]}=+-*/^_,:;<>|" or token in ("\\|", "\\}"):
            return False
        name = token.lstrip("\\")
        return (token in _CLOSING or token == "{" or token[0].isalnum() or token[0] == "." or name in _GREEK or name in _ACCENTS
                or name in _FONTS or name in _TEXT or name in _FUNCTIONS or name in {"frac", "dfrac", "tfrac", "sqrt", "sum", "prod", "infty", "nabla", "lfloor", "lceil", "underbrace"})

    def power(self) -> Any:
        value = self.atom()
        while self.peek() == "^":
            self.take()
            value = self.raised(value)
        return value

    def raised(self, value: Any) -> Any:
        token = self.peek()
        inside = self.peek(1) if token == "{" else token
        if inside in ("T", "\\top", "\\intercal") and (token != "{" or self.peek(2) == "}"):
            self.raw_group()
            self.operations += 1
            return self.sp.Function("transpose")(value)
        self.operations += 1
        exponent = self.group()
        if value.is_number and exponent.is_number and abs(exponent) > 100:
            raise _CannotRead("too large to calculate")
        return self.sp.exp(exponent) if value == self.sp.Symbol("e") and not self.e_is_a_variable else value ** exponent

    def listed(self, closing: str) -> List[Any]:
        values = [self.sum()]
        while self.peek() in (",", ";"):
            self.take()
            if self.peek() in ("\\ldots", "\\dots", "\\cdots"):
                self.take()
                values.append(self.sp.Symbol("..."))
            else:
                values.append(self.sum())
        self.take(closing)
        return values

    def atom(self) -> Any:
        token = self.peek()
        name = token.lstrip("\\")
        sp = self.sp
        if not token:
            raise _CannotRead("the end")
        if token[0].isdigit() or (token[0] == "." and len(token) > 1):
            self.take()
            return sp.Float(token) if "." in token else sp.Integer(token)
        if token in _CLOSING:
            self.take()
            values = self.listed(_CLOSING[token])
            if len(values) > 1:
                return sp.Function("concat" if token == "[" else "tuple")(*values)
            return values[0]
        if token == "{":
            return self.group()
        if token in ("|", "\\|"):
            return self.bars(self.take())
        if token.startswith("\\"):
            if name in ("frac", "dfrac", "tfrac"):
                self.take()
                top = self.group()
                self.operations += 1
                return top / self.group()
            if name == "sqrt":
                self.take()
                self.operations += 1
                return sp.sqrt(self.group())
            if name in ("sum", "prod"):
                return self.big_operator()
            if name == "infty":
                self.take()
                return sp.oo
            if name == "nabla":
                self.take()
                if self.peek() == "_":
                    self.take()
                    name += "_" + self.raw_group()
                self.operations += 1
                return sp.Function(name)(self.power())
            if name in ("lfloor", "lceil"):
                self.take()
                inside = self.sum()
                self.take("\\r" + name[1:])
                self.operations += 1
                return (sp.floor if name == "lfloor" else sp.ceiling)(inside)
            if name == "underbrace":
                self.take()
                inside = self.group()
                if self.peek() == "_":
                    self.take()
                    self.raw_group()
                return inside
            if name in _FUNCTIONS:
                return self.function(self.take()[1:])
        return self.identifier()

    def bars(self, bar: str) -> Any:
        inside = self.sum()
        self.take(bar)
        self.operations += 1
        label = ""
        if self.peek() == "_":
            self.take()
            label = "_" + self.raw_group()
        if bar == "|" and not label:
            return self.sp.Abs(inside) if inside.is_commutative else self.sp.Function("abs")(inside)
        return self.sp.Function("norm" + label)(inside)

    def big_operator(self) -> Any:
        name = self.take()[1:]
        low, high = "", None
        start = self.at
        index = first = None
        for _ in range(2):
            if self.peek() == "_":
                self.take()
                start = self.at
                low = self.raw_group()
                stop = self.at
                match = re.fullmatch(r"([a-zA-Z])=(.+)", low)
                if match:
                    self.at = start + 3  # past "{", the index and "="
                    index, first = self.sp.Symbol(match.group(1)), self.sum()
                    if self.at != stop - 1:
                        raise _CannotRead(low)
                    self.at = stop
            elif self.peek() == "^":
                self.take()
                high = self.group()
        body = self.product()
        self.operations += 1
        if index is None or high is None or not body.is_commutative:
            low += f"}}^{{{high}" if low and high is not None else ""
            return self.sp.Function(f"{name}_{{{low}}}" if low else name)(body)
        kind = self.sp.Sum if name == "sum" else self.sp.Product
        return kind(self.with_index(body, index), (index, first, high))

    def with_index(self, body: Any, index: Any) -> Any:
        """Inside a sum over i, y_i changes with i. A plain symbol would count as a constant."""
        uses = re.compile(rf"(?<![A-Za-z]){index}(?![A-Za-z])")
        for call in body.atoms(self.sp.core.function.AppliedUndef):
            if uses.search(self.labels.get(call.func.__name__, "")):
                raise _CannotRead(f"function that changes with {index}")
        swaps = {}
        for symbol in body.free_symbols:
            base, *labels = self.parts.get(symbol, ("", "", ""))
            places = []
            for sign, label in zip("_^", labels):
                label = label.strip("()^")
                inside = [p.strip() for p in label.split(",")]
                if not uses.search(label):
                    base += f"{sign}{label}" if label else ""
                elif str(index) in inside and all(re.fullmatch(r"\w+", p) for p in inside):
                    places += [self.sp.Integer(p) if p.isdigit() else self.sp.Symbol(p) for p in inside]
                else:
                    raise _CannotRead(f"index {label}")
            if places:
                swaps[symbol] = self.sp.IndexedBase(base)[tuple(places)]
        return body.subs(swaps)

    def function(self, name: str) -> Any:
        label = power = None
        for _ in range(2):
            if self.peek() == "_" and label is None:
                self.take()
                label = self.raw_group()
            elif self.peek() == "^" and power is None:
                self.take()
                power = self.group()
        if name == "arg" and self.peek() in ("\\max", "\\min"):
            return self.function("arg" + self.take()[1:])
        values = None
        if self.peek() in ("(", "[", "\\{"):
            values = self.listed(_CLOSING[self.take()])
        elif name in _FUNCTIONS:
            values = [self.sum() if name.startswith("arg") else self.product() if name in ("max", "min") else self.power()]
        if not values:
            raise _CannotRead(name)
        self.operations += 1
        sp = self.sp
        known = {"sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
                 "exp": sp.exp, "log": sp.log, "ln": sp.log, "max": sp.Max, "min": sp.Min}.get(name)
        plain = all(v.is_commutative for v in values) and not label
        if known and plain and (len(values) > 1) == (name in ("max", "min")):
            value = known(*values)
        else:
            full = name + (f"_{{{label}}}" if label else "")
            self.labels.setdefault(full, label or "")
            value = sp.Function(full)(*values)
        return value ** power if power is not None else value

    def identifier(self) -> Any:
        token = self.take()
        name = token.lstrip("\\")
        matrix = named = False
        if not token.startswith("\\"):
            if not token.isalpha():
                raise _CannotRead(token)
            if len(token) == 2 or (len(token) > 2 and self.peek() not in ("(", "_", "=") and token.isupper() and len(token) < 4):
                # Letters side by side, as in "mc", are multiplied. Read them one at a time.
                self.tokens[self.at - 1: self.at] = list(token)
                name = self.tokens[self.at - 1]
            named = len(name) > 2
            matrix = len(name) == 1 and name.isupper()
        elif name in _GREEK:
            pass
        elif name in _ACCENTS:
            name = f"{self.raw_group()}_{_ACCENTS[name]}"
        elif name in _FONTS:
            matrix = name in ("mathbf", "boldsymbol", "bm")
            inner = self.raw_group()
            name = inner
            named = len(inner) > 2 and inner not in _GREEK
        elif name in _TEXT:
            name = self.raw_group()
            named = len(name) > 1
        else:
            raise _CannotRead(token)
        if not re.fullmatch(r"[\w' -]+", name):
            raise _CannotRead(name)

        label = mark = ""
        while True:
            if self.peek() == "_" and not label:
                self.take()
                label = self.raw_group()
            elif self.peek() == "'":
                self.take()
                mark += "'"
            elif self.peek() == "^" and self.is_label(name, named, label):
                self.take()
                above = self.raw_group()
                mark += "'" * (len(above) // 5) if re.fullmatch(r"(prime)+", above) else "^" + above
            else:
                break
        below = (f"_{label}" if re.fullmatch(r"\w*", label) else f"_{{{label}}}") * bool(label)
        if self.peek() in ("(", "[", "\\{") and (named or name in _USUALLY_FUNCTIONS or self.called(name, mark)):
            self.labels[name + below + mark] = f"{label} {mark}"
            return self.function(name + below + mark)
        self.words += named
        self.symbols += 1
        ordered = matrix or (self.ordered and not token.startswith("\\") and name not in _SCALARS)
        symbol = self.sp.Symbol(name + below + mark, commutative=not ordered)
        self.parts[symbol] = (name + "'" * mark.count("'"), label, mark.replace("'", ""))
        return symbol

    def is_label(self, name: str, named: bool, label: str) -> bool:
        """True when the raised part names the symbol, as in S^{PPR}, x^{(i)} and z_v^t, and is not a power."""
        braces = self.peek(1) == "{"
        first, after = (self.peek(2), self.peek(3)) if braces else (self.peek(1), "}")
        if first in ("*", "\\prime", "+", "(", "\\text", "\\mathrm", "\\times"):
            return True
        if first in ("T", "\\top", "\\intercal") and after == "}":
            return False
        if first == "-":
            # The inverse of a function is not one divided by it.
            inverse = self.peek(3) == "1" and self.peek(4) == "}" and self.peek(5) == "("
            return inverse and (named or name in _USUALLY_FUNCTIONS)
        if named or (first.isalpha() and len(first) > 2):
            return True
        # One letter: an index on a symbol that has an index below too, and for a time step or a layer.
        letter = after in ("}", "+", "-") and (first.isalpha() and len(first) == 1 or first == "\\ell")
        if not letter or (name == "e" and not self.e_is_a_variable):
            return False
        return bool(label) or self.peek(2 + 2 * braces) == "_" or (first in ("t", "l", "\\ell") and name not in _GREEK)

    def called(self, name: str, mark: str) -> bool:
        """True when the brackets after a name hold arguments and do not multiply.

        A product needs brackets only around a sum, as in "a (b + c)". Weights are the exception: "W (r \\odot h)".
        """
        depth, plain = 0, True
        for n, token in enumerate(self.tokens[self.at:], self.at + 1):
            depth += (token in ("(", "[", "{", "\\{")) - (token in (")", "]", "}", "\\}"))
            if depth == 0:
                definition = "=" not in self.tokens[:self.at] and self.tokens[n: n + 1] == ["="]
                if self.tokens[n: n + 1] == ["^"] and name.isupper():
                    return definition  # "A (D)^{-1}"
                return definition or (plain and (name not in ("W", "U", "V") or bool(mark)))
            if depth == 1 and token in (",", ";"):
                return True
            plain = plain and not (depth == 1 and token in _BINARY)
        return False


def _split(text: str) -> List[str]:
    """Split "a = b, \\quad c = d" into its equations. Shapes and ranges, such as "x \\in R^d" and "i = 1, 2", are left out."""
    parts = [p.strip().strip(",;").strip() for p in re.split(r"\\q?quad\b", text)]
    parts = [re.sub(r"\s*\\in\s*\\mathbb\s*\{?[A-Z]\}?\s*(?:\^\s*(?:\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}|\w))?$", "", p) for p in parts if p]
    ranges = re.compile(r"\\?[A-Za-z]+\s*=\s*[^=]*,[^=]*|[\w\\]+\s*\\leq?\b\s*[A-Za-z]\s*\\leq?\b[^=]*|[^=]*\\in\b[^=]*")
    return parts[:1] + [p for p in parts[1:] if not ranges.fullmatch(p)]


def _read(text: str) -> Any:
    parser = _Parser(text)
    result = parser.relation()
    relation = bool(getattr(result, "is_Relational", False))
    # The name of an equation, such as "Soft-thresholding", is not an equation.
    return result if parser.operations and (relation or not parser.words) else None


def to_sympy(expr: str) -> Any:
    """Return a SymPy object, or None when the text is not a formula this parser can read.

    Several equations in one line give a Tuple.
    """
    try:
        text = _tidy(expr)
        if not text or len(text) > 1000:
            return None
        results = [_read(part) for part in _split(text)]
        if None in results:
            return None
        if len(results) == 1:
            return results[0]
        import sympy
        return sympy.Tuple(*results)
    except (ValueError, TypeError, AttributeError, IndexError, RecursionError, ImportError, NotImplementedError):
        return None
