# greedy_matcher.py

import re
from typing import List, Dict
from verb_mapper import map_verb
from verb_mapper import IRREGULAR_VERBS

# NLTK is optional; the project must run without it.
try:
    from nltk.stem import WordNetLemmatizer  # type: ignore
except Exception:  # pragma: no cover
    WordNetLemmatizer = None

try:
    from phrasal_verbs import PHRASAL_VERBS
except Exception:
    PHRASAL_VERBS = {}

# Manual/high-value phrasal mappings (not auto-generated)
# We map obligation-periphrasis to an existing modal entry.
PHRASAL_VERBS.setdefault("have to", {"lemma": "must"})
PHRASAL_VERBS.setdefault("has to", {"lemma": "must"})
PHRASAL_VERBS.setdefault("had to", {"lemma": "must"})

_LEMMATIZER = WordNetLemmatizer() if WordNetLemmatizer is not None else None


def _normalize_spaces(s: str) -> str:
    s = s.lower().strip()
    return re.sub(r"\s+", " ", s)


def is_verb(w: str) -> bool:
    if not w:
        return False
    if w in IRREGULAR_VERBS:
        return True
    # Common auxiliaries + irregular forms that don't match suffix heuristics well
    if w in (
        "be", "am", "is", "are", "was", "were", "been", "being",
        "have", "has", "had",
        "do", "does", "did", "done",
    ):
        return True
    if w.endswith(("ed", "ing", "s", "en")):
        return True
    return False


def _phrasal_code_for(phrase: str, lexicon):
    if phrase not in PHRASAL_VERBS:
        return None
    entry = PHRASAL_VERBS[phrase]

    if isinstance(entry, dict):
        if "ieml" in entry:
            return entry["ieml"]
        lemma = entry.get("lemma")
        if lemma in lexicon:
            return lexicon[lemma]
        return None

    if isinstance(entry, str):
        return entry

    return None


def lookup_word(term: str, lexicon: Dict[str, str]):
    key = _normalize_spaces(term)

    # 1 direct match
    if key in lexicon:
        return lexicon[key]

    # 1b common lexicon convention: verbs stored as "to <lemma>"
    # e.g. lexicon has "to be" but input is "be" or "is".
    if " " not in key:
        to_key = f"to {key}"
        if to_key in lexicon:
            return lexicon[to_key]

    # 2 phrasal verbs
    p = _phrasal_code_for(key, lexicon)
    if p:
        return p

    # Only for single words
    if " " in key:
        return None

    # 3/4 lemma lookups (optional: WordNet via NLTK)
    if _LEMMATIZER is not None:
        try:
            v = _LEMMATIZER.lemmatize(key, "v")
        except LookupError:
            v = None
        if v and v in lexicon:
            return lexicon[v]

        try:
            n = _LEMMATIZER.lemmatize(key, "n")
        except LookupError:
            n = None
        if n and n in lexicon:
            return lexicon[n]

    # 5 semantic verb mapping
    if is_verb(key):
        sem = map_verb(key)
        sem = _normalize_spaces(sem)
        if sem in lexicon:
            return lexicon[sem]
        to_sem = f"to {sem}"
        if to_sem in lexicon:
            return lexicon[to_sem]

    # 6 strip endings
    for suf in ("ing", "ed", "es", "s"):
        if key.endswith(suf):
            base = key[:-len(suf)]
            if base in lexicon:
                return lexicon[base]

    return None


def greedy_match(text_or_tokens, lexicon: Dict[str, str], max_phrase_len=12):
    if isinstance(text_or_tokens, str):
        words = _normalize_spaces(text_or_tokens).split()
    else:
        words = [_normalize_spaces(w) for w in text_or_tokens]

    i = 0
    result = []
    n = len(words)

    while i < n:
        matched = None
        matched_len = 1

        # longest first
        for L in range(min(max_phrase_len, n - i), 0, -1):
            chunk = " ".join(words[i:i + L])
            if chunk in lexicon or chunk in PHRASAL_VERBS:
                matched = chunk
                matched_len = L
                break

        if matched:
            result.append(matched)
            i += matched_len
        else:
            result.append(words[i])
            i += 1

    return result
