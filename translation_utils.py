"""translation_utils.py

Legacy compatibility layer.

You now have newer, better implementations in:
- greedy_matcher.py (lookup_word / greedy_match)
- compose_utils.py (compose_ieml)

This file keeps the old API surface so any thesis experiments or notebooks
don’t break, but avoids duplicating logic.
"""

import json
import re

from compose_utils import compose_ieml as _compose_ieml
from greedy_matcher import greedy_match as _greedy_match
from greedy_matcher import lookup_word as _lookup_word


def lookup_word(word, lexicon):
    return _lookup_word(word, lexicon)


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def greedy_match(text: str, lexicon, max_phrase_len=6):
    return _greedy_match(normalize_text(text), lexicon, max_phrase_len=max_phrase_len)


def compose_ieml(tokens, lexicon):
    return _compose_ieml(tokens, lexicon)


# ========================================================
#  **NEW SECTION**
#  IEML → ENGLISH (reverse translation)
# ========================================================

def load_reverse_lexicon(path="reverse_lexicon.json"):
    """
    Load IEML→English dictionary.
    Format: { "i.e.m.l.-": ["english phrase", ...] }
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print("ERROR loading reverse_lexicon.json:", e)
        return {}


def ieml_to_english(ieml_str: str, reverse_lexicon: dict):
    """
    Convert an IEML expression into an English textual explanation.
    This is simple: split IEML codes and look each up in reverse dictionary.
    """
    if not ieml_str:
        return "(empty input)"

    tokens = re.split(r"[ *]+", ieml_str.strip())
    results = []

    for t in tokens:
        t = t.strip()
        if not t:
            continue

        if t in reverse_lexicon:
            results.append(", ".join(reverse_lexicon[t]))
        else:
            results.append(f"[UNKNOWN:{t}]")

    return " | ".join(results)
