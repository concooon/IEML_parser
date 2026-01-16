# verb_mapper.py

from grammar_utils import ensure_wordnet

# NLTK is optional; the project must run without it.
try:
    from nltk.stem import WordNetLemmatizer  # type: ignore
except Exception:  # pragma: no cover
    WordNetLemmatizer = None

_LEMMATIZER = WordNetLemmatizer() if WordNetLemmatizer is not None else None


IRREGULAR_VERBS = {
    "spoke": "speak",
    "spoken": "speak",
    "ate": "eat",
    "eaten": "eat",
    "went": "go",
    "gone": "go",
    "made": "make",
    "said": "say",
    "saw": "see",
    "seen": "see",
    "told": "tell",
    "came": "come",
    "gave": "give",
    "knew": "know",
    "did": "do",
    "does": "do",
    "done": "do",
    "was": "be",
    "were": "be",
    "am": "be",
    "is": "be",
    "are": "be",
    "been": "be",
    "being": "be",

    # Auxiliaries that don't suffix-strip cleanly offline
    "has": "have",
    "had": "have",
    "having": "have",
}


# Common near-synonyms to match lexicon lemmas.
VERB_SYNONYMS = {
    "talk": "speak",
}


CAUSAL_MAP = {
    # cause / effect
    "cause":       "has for effect",
    "causes":      "has for effect",
    "caused":      "has for effect",

    # leads-to
    "lead":        "has for consequence",
    "leads":       "has for consequence",
    "led":         "has for consequence",

    # is caused by
    "result":      "has as the reason",    # fallback
    "results":     "has as the reason",
    "resulted":    "has as the reason",
}


def map_verb(word: str) -> str | None:
    """Returns the *semantic* verb phrase to lookup in the lexicon."""

    w = word.lower().strip()

    # irregular verbs
    if w in IRREGULAR_VERBS:
        w = IRREGULAR_VERBS[w]

    # common synonyms
    if w in VERB_SYNONYMS:
        w = VERB_SYNONYMS[w]

    # causal verbs → semantic phrases
    if w in CAUSAL_MAP:
        return CAUSAL_MAP[w]

    # lemmatize fallback (optional: wordnet)
    # NOTE: avoid ensuring/downloading tokenizer data here; WordNet is separate.
    if _LEMMATIZER is not None and ensure_wordnet():
        try:
            return _LEMMATIZER.lemmatize(w, "v")
        except LookupError:
            pass

    # Offline / no-wordnet fallback: crude suffix stripping.
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) > len(suf) + 1:
            return w[: -len(suf)]

    return w
