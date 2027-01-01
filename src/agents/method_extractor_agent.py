"""
Agent 4: Method Extractor Agent (Upgraded - Phase 3 + Dual Model + Rules)
Responsibility: Extract structured method information with confidence scoring
              and detailed architecture breakdown for code generation.

Uses LLMRouter with role="reasoner" for extraction tasks.
Loads comprehensive rules from data/rules/ for high-quality extraction.

Implements a simplified Conformal Prediction framework:
  - Each extracted field gets a confidence score (0.0–1.0)
  - Fields explicitly stated in the paper get high scores
  - Fields inferred by the LLM (not directly quoted) get lower scores
  - Low-confidence fields are flagged for downstream agents

LLM Strategy:
  - Primary: LLMRouter with role="reasoner" (auto-selects best model)
  - Rules: Comprehensive 10k+ line rule files for pattern matching
  - Fallback: Heuristic regex-based extraction
"""

import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import EXTRACTION_TEMPERATURE, MAX_TEXT_LENGTH_FOR_LLM, LOW_CONFIDENCE_THRESHOLD
from llm_router import LLMRouter
from method_extractor import MethodText, extract_method_entities, read_method
from schemas import ArchitectureDetail, ConfidenceScore, MethodStruct
from rules import RuleLoader, load_rules_for_agent
from .base import BaseAgent, AgentMessage, AgentResponse

logger = logging.getLogger(__name__)

# ── Enriched extraction prompt ────────────────────────

EXTRACTION_PROMPT = """You are a precise scientific paper analyzer specializing in deep learning architectures. Extract ONLY information that is EXPLICITLY stated in the text below. Do NOT guess or infer values that are not mentioned.

TEXT:
{text}

Extract a JSON object with these fields. For each field, ONLY include values you can directly find in the text. Leave fields as null/empty if not explicitly stated:

{{
  "algorithm_name": "EXACT name of the primary algorithm/method as stated in the paper (e.g. 'CNN-BiLSTM with Attention Mechanism', NOT just 'Transformer')",
  "paper_summary": "2-3 sentence summary of what the paper proposes and how it works",
  "equations": ["The equations of the proposed method as LaTeX formulas, not their names"],
  "datasets": ["List of dataset names explicitly mentioned (e.g. 'CIFAR-10', 'FER2013', 'ImageNet')"],
  "training": {{
    "optimizer": "Optimizer name (e.g. 'Adam', 'SGD') or null",
    "loss": "Loss function name (e.g. 'CrossEntropyLoss', 'MSE') or null",
    "epochs": "Number of training epochs (integer) or null",
    "learning_rate": "Learning rate value (float) or null",
    "batch_size": "Batch size (integer) or null",
    "weight_decay": "Weight decay (float) or null",
    "schedule": "Learning rate schedule with its numbers, including warm-up, or null",
    "details": ["Other settings of the proposed method with their values, e.g. 'beta2 = 0.99', 'EMA decay 0.95'"]
  }},
  "architecture": {{
    "layer_types": ["ORDERED list of all layer types in the model, e.g. ['Conv2D', 'BatchNorm', 'ReLU', 'MaxPool', 'BiLSTM', 'Attention', 'Dense']"],
    "input_shape": "Input tensor shape if mentioned, e.g. '(batch, 3, 48, 48)' or null",
    "output_shape": "Output tensor shape if mentioned, e.g. '(batch, 7)' or null",
    "num_classes": "Number of output classes (integer) or null",
    "hidden_dims": [128, 256],
    "attention_type": "Type of attention mechanism ('self', 'cross', 'multi-head', 'additive', 'bahdanau') or null",
    "preprocessing": ["Data preprocessing steps mentioned, e.g. 'resize to 48x48', 'grayscale conversion', 'normalization'"],
    "key_components": ["Named architectural components, e.g. 'ResidualBlock', 'SqueezeExcitation', 'DropoutLayer', 'BatchNorm']"]
  }},
  "inputs_description": "What the model takes as input (e.g. 'facial expression images 48x48 grayscale')",
  "outputs_description": "What the model produces (e.g. '7-class emotion prediction')",
  "references": ["Citation markers like [1], [2]"]
}}

CRITICAL RULES:
1. Return ONLY valid JSON. No markdown, no explanation, no code fences.
2. If a value is NOT explicitly stated in the text, use null (not a guess).
3. For algorithm_name: use the FULL name as the paper describes it (e.g. "CNN-BiLSTM with Attention" not just "CNN").
4. For architecture.layer_types: list EVERY distinct layer type mentioned, in the order they appear in the model.
5. For equations: write each formula in LaTeX, e.g. "h = \\sigma(W x + b)". Never give only its name. PDF text breaks formulas apart, so put the pieces back together, and leave a formula out if you cannot tell what it says.
6. For numerical values (epochs, learning_rate, batch_size), only include if a specific number is given."""


def _as_text(value: Any) -> Optional[str]:
    """Turn one extracted value into text. Models sometimes return an object with a name."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("name", "equation", "latex", "formula", "value", "type", "description", "title"):
            if isinstance(value.get(key), (str, int, float)):
                return str(value[key])
        return ", ".join(str(v) for v in value.values() if isinstance(v, (str, int, float))) or None
    if isinstance(value, (list, tuple)):
        return ", ".join(t for t in map(_as_text, value) if t) or None
    return str(value)


def _unwrap(value: Any) -> Any:
    """Models often answer {"value": ..., "confidence": 0.9}. Keep the value only."""
    if isinstance(value, dict):
        for key in ("value", "values"):
            if key in value:
                return _unwrap(value[key])
        return {k: _unwrap(v) for k, v in value.items() if k != "confidence"}
    if isinstance(value, list):
        return [_unwrap(v) for v in value]
    return value


# 2×10−4, 1e-4, 10^-4, 4,096 or 0.001. PDF text often loses the raised position: "2×10−4".
_TEN = r"10\s*\^?\s*\{?\s*([-−–]\s*\d{1,2})\}?"
_NUMBER = re.compile(
    rf"(?<![\w.])(?:(\d+(?:\.\d+)?)\s*(?:×|x|\*|·|\\times|\\cdot)\s*{_TEN}|{_TEN}(?!\d)|"
    r"(\d+(?:\.\d+)?)\s*[eE]\s*([-−–+]?\s*\d{1,2})(?!\w)|(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?|\.\d+))"
)


def _read_number(match: "re.Match[str]") -> float:
    base, power, lone, mantissa, exponent, plain = match.groups()
    if plain:
        return float(plain.replace(",", ""))
    sign = re.sub(r"[−–]", "-", re.sub(r"\s", "", power or lone or exponent))
    return float(f"{base or mantissa or 1}e{sign}")


def _as_number(value: Any, kind: type) -> Any:
    """Turn a value such as "100,000 steps" or "2×10−4" into a number, or None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return kind(value)
    text = str(value).strip()
    match = _NUMBER.match(text)
    if match and re.match(r"\s*(?:[*/×·^]|\\)", text[match.end():]):
        match = None  # the start of a formula
    if not match and not re.search(r"[\^*/=(]", text):  # a formula, such as a learning rate schedule
        match = _NUMBER.search(text)
    return kind(_read_number(match)) if match else None


def normalize_extraction(data: Dict[str, Any]) -> Dict[str, Any]:
    """Make the model's JSON match the types in MethodStruct."""
    def texts(value: Any) -> List[str]:
        items = value if isinstance(value, list) else [value]
        return [t for t in map(_as_text, items) if t]

    out = _unwrap(data)
    for field in ("algorithm_name", "paper_summary"):
        out[field] = _as_text(out.get(field))
    for field in ("equations", "datasets", "references"):
        out[field] = texts(out.get(field))
    # "\beta" with one backslash is valid JSON for a backspace and "eta". Put it back.
    for read_as, letter in (("\b", "b"), ("\f", "f"), ("\t", "t"), ("\r", "r"), ("\n", "n")):
        out["equations"] = [re.sub(read_as + r"(?=[a-zA-Z])", lambda _: "\\" + letter, e) for e in out["equations"]]
    for field in ("inputs", "outputs"):
        value = out.get(field)
        if isinstance(value, dict):
            out[field] = {str(k): _as_text(v) or "" for k, v in value.items()}
        elif value is not None:
            out[field] = _as_text(value)

    training = out.get("training") if isinstance(out.get("training"), dict) else {}
    epochs = training.get("epochs")
    if isinstance(epochs, str) and "step" in epochs.lower():
        epochs = None  # training steps are not epochs
    out["training"] = {
        "optimizer": _as_text(training.get("optimizer")),
        "loss": _as_text(training.get("loss")),
        "epochs": _as_number(epochs, int),
        "learning_rate": _as_number(training.get("learning_rate"), float),
        "batch_size": _as_number(training.get("batch_size"), int),
        "weight_decay": _as_number(training.get("weight_decay"), float),
        "schedule": _as_text(training.get("schedule")),
        "details": texts(
            [f"{k} = {_as_text(v)}" for k, v in training["details"].items()]
            if isinstance(training.get("details"), dict) else training.get("details")
        ),
    }

    arch = out.get("architecture") if isinstance(out.get("architecture"), dict) else {}
    dims = arch.get("hidden_dims") or []
    if isinstance(dims, dict):
        dims = list(dims.values())
    elif not isinstance(dims, list):
        dims = [dims]
    out["architecture"] = {
        "layer_types": texts(arch.get("layer_types")),
        "input_shape": _as_text(arch.get("input_shape")),
        "output_shape": _as_text(arch.get("output_shape")),
        "num_classes": _as_number(arch.get("num_classes"), int),
        "hidden_dims": [n for n in (_as_number(_as_text(d), int) for d in dims) if n is not None],
        "attention_type": _as_text(arch.get("attention_type")),
        "preprocessing": texts(arch.get("preprocessing")),
        "key_components": texts(arch.get("key_components")),
    }
    return out


class MethodExtractorAgent(BaseAgent):
    """Agent for extracting structured method information with confidence scoring."""

    def __init__(self, model: Optional[str] = None):
        super().__init__("method_extractor", "Method Extractor Agent")
        self._router = LLMRouter()
        self._rules = self._load_rules()

    def _load_rules(self) -> Optional[Dict[str, Any]]:
        """Load comprehensive extraction rules."""
        try:
            rules = load_rules_for_agent("method_extraction")
            logger.info(f"[MethodExtractor] Loaded rules version {rules.version}")
            return rules
        except FileNotFoundError:
            logger.warning("[MethodExtractor] Rules not found, using default prompt")
            return None
        except Exception as e:
            logger.error(f"[MethodExtractor] Error loading rules: {e}")
            return None

    def process(self, message: AgentMessage) -> AgentResponse:
        """Extract method information with per-field confidence scores."""
        payload = message.payload
        text = payload.get("text", "")
        chunks = payload.get("chunks", [])

        if not text and not chunks:
            return AgentResponse(
                success=False,
                error="Missing 'text' or 'chunks' in payload",
            )

        try:
            method_text = text if text else "\n\n".join(chunks)

            # Choose what the model reads: the method, and the training settings given elsewhere
            found = read_method(method_text)
            logger.info(f"[MethodExtractor] {found.note}")

            # Try LLM extraction with confidence scoring
            method_struct = self._extract_with_confidence(found, method_text)

            if method_struct is None:
                # Fallback to heuristic extraction
                logger.info("[MethodExtractor] LLM unavailable, using heuristic extraction")
                method_struct = self._heuristic_with_confidence(method_text)

            method_struct.confidence["method_text"] = ConfidenceScore(
                score=found.score,
                source="explicit" if found.found_by == "heading" else "inferred",
                evidence=found.note,
            )

            return AgentResponse(
                success=True,
                data={
                    "method_struct": method_struct.model_dump(),
                    "method_sections": found.sections if found.found_by != "nothing" else [],
                    "method_text": found.text,
                    "overall_confidence": method_struct.overall_confidence(),
                    "low_confidence_fields": method_struct.low_confidence_fields(),
                },
            )
        except Exception as e:
            return AgentResponse(
                success=False,
                error=f"Method extraction failed: {str(e)}",
            )

    # ─── LLM Extraction with Confidence ──────────────

    def _extract_with_confidence(self, found: MethodText, full_text: str) -> Optional[MethodStruct]:
        """Extract method information using LLM with confidence scoring."""
        # Step 1: Extract structured data via LLMRouter
        raw_data = self._llm_extract(found.text)
        if not raw_data:
            return None

        # Step 2: Compute confidence scores by cross-referencing with source text
        confidence = self._compute_confidence(raw_data, full_text)

        # Step 3: Build architecture detail
        arch_data = raw_data.pop("architecture", {})
        if isinstance(arch_data, dict):
            architecture = ArchitectureDetail(**arch_data)
        else:
            architecture = ArchitectureDetail()

        # Step 4: Build MethodStruct with confidence and architecture
        try:
            method_struct = MethodStruct(
                **raw_data,
                architecture=architecture,
                confidence=confidence,
            )
            return method_struct
        except Exception as e:
            logger.warning(f"[MethodExtractor] Failed to build MethodStruct: {e}")
            # Try building with just the basic fields
            try:
                safe_data = {
                    "algorithm_name": raw_data.get("algorithm_name"),
                    "equations": raw_data.get("equations", []),
                    "datasets": raw_data.get("datasets", []),
                    "paper_summary": raw_data.get("paper_summary"),
                    "architecture": architecture,
                    "confidence": confidence,
                }
                training = raw_data.get("training", {})
                if isinstance(training, dict):
                    safe_data["training"] = training
                return MethodStruct(**safe_data)
            except Exception as e2:
                logger.warning(f"[MethodExtractor] Fallback build also failed: {e2}")
                return None

    def _llm_extract(self, text: str) -> Optional[Dict[str, Any]]:
        """Run the LLM extraction with rules-enhanced prompt via LLMRouter."""
        # Build prompt with rules if available
        if self._rules:
            rules_context = RuleLoader.format_for_llm(self._rules, max_chars=6000)
            prompt = f"""{rules_context}

---

Now extract method information from this research paper text:

TEXT:
{text[:MAX_TEXT_LENGTH_FOR_LLM]}

Extract a JSON object following the patterns and rules above. For each field, indicate your confidence based on evidence strength in the text.

Return ONLY valid JSON with these fields:
- algorithm_name
- paper_summary
- equations
- datasets
- training (optimizer, loss, epochs, learning_rate, batch_size, weight_decay, schedule, details)
- architecture (layer_types, input_shape, output_shape, num_classes, hidden_dims, attention_type, preprocessing, key_components)
- inputs
- outputs
- references

CRITICAL:
1. Use patterns from the rules above
2. Only extract explicitly stated information
3. Use null for values not mentioned
4. Return ONLY JSON, no markdown or explanation
5. equations: a list of LaTeX strings, one for each formula of the proposed method, e.g. "h = \\\\sigma(W x + b)". Never give only a name such as "softmax attention". PDF text breaks formulas apart, so put the pieces back together, and leave a formula out if you cannot tell what it says
6. training: use the settings of the proposed method, not those of a baseline. They are often in the passages from other parts of the paper. learning_rate, weight_decay, epochs and batch_size are plain numbers (2×10−4 is 0.0002). schedule is a short text with the warm-up and the decay. details is a list of other settings with their values, such as "beta2 = 0.99" or "EMA decay 0.95"
"""
        else:
            # Fallback to default prompt
            prompt = EXTRACTION_PROMPT.format(text=text[:MAX_TEXT_LENGTH_FOR_LLM])

        result = self._router.chat_json(
            role="reasoner",
            messages=[{"role": "user", "content": prompt}],
            temperature=EXTRACTION_TEMPERATURE,
        )

        if result:
            result = normalize_extraction(result)
            logger.info(
                f"[MethodExtractor] LLM extracted: algorithm={result.get('algorithm_name')}, "
                f"layers={result.get('architecture', {}).get('layer_types', [])}, "
                f"datasets={result.get('datasets', [])}"
            )
            return result

        logger.warning("[MethodExtractor] LLM returned empty/unparseable result")
        return None

    # ─── Conformal Prediction: Confidence Scoring ─────

    def _compute_confidence(self, data: Dict[str, Any], source_text: str) -> Dict[str, ConfidenceScore]:
        """
        Compute per-field confidence using source text cross-referencing.

        Scoring rules:
          1.0  — Value is directly quoted from the text (exact match)
          0.85 — Value substring found in text (partial match)
          0.6  — Field type is mentioned but exact value unclear
          0.3  — Value appears to be inferred/hallucinated (no match in text)
          0.0  — Field is null/empty (no extraction attempted)
        """
        confidence: Dict[str, ConfidenceScore] = {}

        # Score algorithm_name
        algo = data.get("algorithm_name")
        if algo:
            score, evidence = self._score_string_field(algo, source_text)
            confidence["algorithm_name"] = ConfidenceScore(
                score=score,
                source="explicit" if score >= 0.85 else "inferred",
                evidence=evidence,
            )

        # Score datasets
        datasets = data.get("datasets", [])
        if datasets:
            dataset_scores = []
            for ds in datasets:
                score, evidence = self._score_string_field(ds, source_text)
                dataset_scores.append(score)
            avg = sum(dataset_scores) / len(dataset_scores) if dataset_scores else 0.0
            confidence["datasets"] = ConfidenceScore(
                score=avg,
                source="explicit" if avg >= 0.85 else "inferred",
                evidence=f"Found {len([s for s in dataset_scores if s >= 0.85])}/{len(datasets)} datasets in text",
            )

        # Score training parameters
        training = data.get("training", {})
        if isinstance(training, dict):
            for param in ["optimizer", "loss", "epochs", "learning_rate", "batch_size", "weight_decay", "schedule"]:
                value = training.get(param)
                if value is not None:
                    score, evidence = self._score_training_param(param, value, source_text)
                    confidence[f"training.{param}"] = ConfidenceScore(
                        score=score,
                        source="explicit" if score >= 0.85 else "inferred",
                        evidence=evidence,
                    )

        # Score equations
        equations = data.get("equations", [])
        if equations:
            eq_scores = []
            for eq in equations:
                score = self._score_equation(eq, source_text)
                eq_scores.append(score)
            avg = sum(eq_scores) / len(eq_scores) if eq_scores else 0.0
            confidence["equations"] = ConfidenceScore(
                score=avg,
                source="explicit" if avg >= 0.85 else "inferred",
                evidence=f"The symbols of {len([s for s in eq_scores if s >= 0.85])}/{len(equations)} equations are in the text",
            )

        # Score architecture details
        arch = data.get("architecture", {})
        if isinstance(arch, dict) and arch.get("layer_types"):
            layer_scores = []
            for layer in arch["layer_types"]:
                score, _ = self._score_string_field(layer, source_text)
                layer_scores.append(score)
            avg = sum(layer_scores) / len(layer_scores) if layer_scores else 0.0
            confidence["architecture.layer_types"] = ConfidenceScore(
                score=avg,
                source="explicit" if avg >= 0.85 else "inferred",
                evidence=f"Found {len([s for s in layer_scores if s >= 0.85])}/{len(arch['layer_types'])} layers in text",
            )

        return confidence

    def _score_string_field(self, value: str, source_text: str) -> Tuple[float, Optional[str]]:
        """Score a string field by checking if it appears in the source text."""
        if not value:
            return 0.0, None

        value_lower = value.lower().strip()
        text_lower = source_text.lower()

        # Exact substring match
        if value_lower in text_lower:
            idx = text_lower.index(value_lower)
            start = max(0, idx - 30)
            end = min(len(source_text), idx + len(value) + 30)
            evidence = source_text[start:end].strip()
            return 1.0, f"...{evidence}..."

        # Fuzzy: check if all significant words appear
        words = [w for w in value_lower.split() if len(w) > 2]
        if words:
            found = sum(1 for w in words if w in text_lower)
            ratio = found / len(words)
            if ratio >= 0.8:
                return 0.85, f"Most words found ({found}/{len(words)})"
            elif ratio >= 0.5:
                return 0.6, f"Some words found ({found}/{len(words)})"

        return 0.3, "Not found in source text — possibly inferred"

    def _score_training_param(self, param: str, value: Any, source_text: str) -> Tuple[float, Optional[str]]:
        """Score a training setting. A number only counts when it stands near the words for it."""
        if isinstance(value, str):
            return self._score_string_field(value, source_text)

        words = {
            "learning_rate": r"learning[\s-]*rates?|\blr\b|step size",
            "batch_size": r"batch",
            "epochs": r"epoch",
            "weight_decay": r"weight[\s-]*decay",
        }[param]

        def same(number: float) -> bool:
            return abs(number - value) <= 1e-6 * max(abs(value), 1e-12)

        for match in re.finditer(words, source_text, re.IGNORECASE):
            start, end = max(0, match.start() - 100), match.end() + 150
            near = re.sub(r"\s+", " ", source_text[start:end])
            if any(same(_read_number(n)) for n in _NUMBER.finditer(near)):
                return 1.0, f"...{near.strip()}..."
        if any(same(_read_number(n)) for n in _NUMBER.finditer(source_text)):
            return 0.4, f"{value} is in the paper, but not near the words for this setting"
        return 0.3, f"Value '{value}' not found in text"

    @staticmethod
    def _score_equation(equation: str, source_text: str) -> float:
        """LaTeX never matches PDF text letter by letter, so look for the symbols it uses."""
        greek = dict(zip(
            "alpha beta gamma delta epsilon varepsilon zeta eta theta kappa lambda mu nu xi pi rho sigma tau phi varphi chi psi omega".split(),
            ["α", "β", "γ", "δ", "ϵε", "εϵ", "ζ", "η", "θ", "κ", "λ", "μµ", "ν", "ξ", "π", "ρ", "σ", "τ", "ϕφ", "φϕ", "χ", "ψ", "ω"],
        ))
        flat = re.sub(r"\s", "", source_text)
        names = set()
        for command, letters in re.findall(r"\\([A-Za-z]+)|([A-Za-z]{2,})", equation):
            if command in greek:
                names.add(greek[command])
            elif len(letters) > 2:
                names.add(letters)
        if not names:
            return 0.85 if re.search(r"[=+]", equation) else 0.3
        seen = sum(name in flat if name.isascii() else any(c in flat for c in name) for name in names)
        return 0.85 if seen >= 0.8 * len(names) else 0.6 if seen >= 0.5 * len(names) else 0.3

    # ─── Heuristic Fallback with Confidence ───────────

    def _heuristic_with_confidence(self, text: str) -> MethodStruct:
        """Heuristic extraction with confidence scores."""
        base = extract_method_entities(text)

        confidence: Dict[str, ConfidenceScore] = {}

        if base.algorithm_name:
            score, evidence = self._score_string_field(base.algorithm_name, text)
            confidence["algorithm_name"] = ConfidenceScore(
                score=score, source="heuristic", evidence=evidence,
            )

        if base.datasets:
            confidence["datasets"] = ConfidenceScore(
                score=1.0, source="heuristic", evidence="Found via regex pattern matching",
            )

        if base.equations:
            confidence["equations"] = ConfidenceScore(
                score=0.7, source="heuristic", evidence="Found via regex (may be incomplete)",
            )

        base.confidence = confidence
        return base

    def get_capabilities(self) -> Dict[str, Any]:
        return {
            "description": "Extract structured method information with architecture details and conformal prediction confidence scoring",
            "extraction_method": "LLMRouter (role=reasoner) with heuristic fallback",
            "confidence_scoring": "Per-field conformal prediction (0.0-1.0)",
            "architecture_extraction": "Layer types, dims, attention, preprocessing, key components",
            "output_format": "MethodStruct JSON with ArchitectureDetail and confidence scores",
        }
