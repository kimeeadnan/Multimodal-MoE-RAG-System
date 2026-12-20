"""Rule-based Mixture-of-Experts (MoE) router.

Three retrieval experts:

- ``visual``  -> ColPali + FAISS over the whole page corpus (no narrowing)
- ``text``    -> Weaviate dense (BGE-small) search narrows candidate doc_ids
- ``keyword`` -> Weaviate BM25 search narrows candidate doc_ids

The router is deliberately rule-based (interpretable, debuggable). On top of the
hard decision it also exposes soft "gate" scores (softmax over hand-tuned
logits) so the UI can show how confident the routing was.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Tuple

EXPERTS: Tuple[str, ...] = ("visual", "text", "keyword")

# Structural cues that the answer lives in the page layout / an image.
VISUAL_CUES: Tuple[str, ...] = (
    "page",
    "figure",
    "fig.",
    "table",
    "chart",
    "graph",
    "diagram",
    "image",
    "photo",
    "poster",
    "logo",
    "map",
    "plot",
    "screenshot",
    "shown",
    "pictured",
    "depicted",
)

# Appearance words: only count as visual when combined with a structural cue.
APPEARANCE_WORDS: Tuple[str, ...] = (
    "color",
    "colour",
    "wearing",
    "holding",
    "background",
    "left",
    "right",
)

WH_WORDS: Tuple[str, ...] = ("who", "what", "when", "where", "which", "whom", "whose", "how many", "how much")

SHORT_ENTITY_MAX_TOKENS = 6

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.'\-]*")


@dataclass(frozen=True)
class RouterFeatures:
    n_tokens: int = 0
    visual_cues: List[str] = field(default_factory=list)
    appearance_words: List[str] = field(default_factory=list)
    wh_word: str = ""
    n_capitalized: int = 0
    has_number: bool = False
    has_quote: bool = False
    gate_scores: Dict[str, float] = field(default_factory=dict)


def _tokens(query: str) -> List[str]:
    return _TOKEN_RE.findall(query)


def _find_cues(q_lower: str, cues: Tuple[str, ...]) -> List[str]:
    found = []
    for cue in cues:
        pattern = r"\b" + re.escape(cue.rstrip(".")) + (r"\." if cue.endswith(".") else r"s?\b")
        if re.search(pattern, q_lower):
            found.append(cue)
    return found


def _leading_wh(q_lower: str) -> str:
    stripped = q_lower.lstrip(" \"'(")
    for wh in WH_WORDS:
        if stripped.startswith(wh + " ") or stripped == wh:
            return wh
    return ""


def extract_features(query: str) -> RouterFeatures:
    q_lower = query.lower().strip()
    toks = _tokens(query)
    # Capitalized tokens not at the start of the sentence ~ named entities.
    n_cap = sum(1 for t in toks[1:] if t[:1].isupper())
    return RouterFeatures(
        n_tokens=len(toks),
        visual_cues=_find_cues(q_lower, VISUAL_CUES),
        appearance_words=_find_cues(q_lower, APPEARANCE_WORDS),
        wh_word=_leading_wh(q_lower),
        n_capitalized=n_cap,
        has_number=any(ch.isdigit() for ch in query),
        has_quote=('"' in query) or ("“" in query),
    )


def _gate_scores(f: RouterFeatures) -> Dict[str, float]:
    """Soft gate: softmax over simple linear logits (for diagnostics / UI)."""
    logits = {
        "visual": 2.5 * len(f.visual_cues) + 0.5 * len(f.appearance_words) * bool(f.visual_cues),
        "text": 1.0 + 0.08 * max(0, f.n_tokens - SHORT_ENTITY_MAX_TOKENS),
        "keyword": 1.2 * bool(f.wh_word)
        + 0.6 * min(f.n_capitalized, 3)
        + 0.5 * f.has_quote
        + 0.3 * f.has_number
        + 0.8 * (0 < f.n_tokens <= SHORT_ENTITY_MAX_TOKENS),
    }
    m = max(logits.values())
    exps = {k: math.exp(v - m) for k, v in logits.items()}
    z = sum(exps.values())
    return {k: round(exps[k] / z, 4) for k in EXPERTS}


def decide_route(query: str) -> Tuple[str, str, RouterFeatures]:
    """Return ``(expert, reason, features)`` for a query.

    Priority:
      1. Structural visual cue (page/figure/table/...) -> ``visual``
      2. Leading wh-word (who/when/where/...)          -> ``keyword``
      3. Short, entity-like query                      -> ``keyword``
      4. Everything else                               -> ``text``
    """
    f = extract_features(query)
    f = RouterFeatures(**{**asdict(f), "gate_scores": _gate_scores(f)})

    if not query.strip():
        return "visual", "visual:empty_query", f
    if f.visual_cues:
        return "visual", f"visual:cue={f.visual_cues[0]}", f
    if f.wh_word:
        return "keyword", "keyword:wh_question", f
    if f.n_tokens <= SHORT_ENTITY_MAX_TOKENS and (f.n_capitalized > 0 or f.has_quote):
        return "keyword", "keyword:short_entity", f
    return "text", "text:default", f


def route_expert(query: str) -> str:
    return decide_route(query)[0]


def features_to_dict(features: RouterFeatures) -> Dict[str, Any]:
    return asdict(features)


def example_routing_cases() -> List[Dict[str, str]]:
    """Canonical examples used by tests and the UI."""
    return [
        {"query": "What color is the logo shown in the image?", "expected": "visual"},
        {"query": "Table 2 revenue by quarter", "expected": "visual"},
        {"query": "In the figure on page 3, how many bars are there?", "expected": "visual"},
        {"query": "Who directed the film Jaws?", "expected": "keyword"},
        {"query": "Who directed the film that won Best Picture in 1998?", "expected": "keyword"},
        {"query": "When was the Eiffel Tower completed?", "expected": "keyword"},
        {"query": "\"Bohemian Rhapsody\" release year", "expected": "keyword"},
        {
            "query": "Describe the main reason the treaty was considered a turning point for the region",
            "expected": "text",
        },
        {
            "query": "Is there a primary color theme described in the abstract?",
            "expected": "text",
        },
    ]
