# grammar_utils.py

import os
import re
import threading
from functools import lru_cache

# NLTK is optional. The app (and tests) must run without it by default.
try:
    import nltk  # type: ignore
    from nltk.tag import pos_tag  # type: ignore
    from nltk.stem import WordNetLemmatizer  # type: ignore
except Exception:  # pragma: no cover
    nltk = None
    pos_tag = None
    WordNetLemmatizer = None


_NLTK_BASIC_READY = False
_NLTK_TAGGER_READY = False
_NLTK_LOCK = threading.Lock()
_LEMMATIZER = None


def ensure_nltk_data() -> None:
    """Ensure required NLTK resources exist.

    We avoid unconditional downloads at import time because that can freeze
    the GUI and may fail on offline machines.
    """
    global _NLTK_BASIC_READY, _NLTK_TAGGER_READY
    if _NLTK_BASIC_READY:
        return

    if nltk is None:
        raise ModuleNotFoundError(
            "NLTK is not installed. Install it with: pip install nltk, or run without NLTK "
            "by leaving COACH_USE_NLTK_TOKENIZER and COACH_USE_NLTK_POS_TAG unset."
        )

    with _NLTK_LOCK:
        if _NLTK_BASIC_READY:
            return

        # NLTK resource names have changed across versions.
        # - Some releases require `punkt_tab` (tokenizers/punkt_tab/english/)
        # - Some releases require `averaged_perceptron_tagger_eng`
        #
        # Tokenizers are required for basic operation.
        required_tokenizers = [
            ("punkt", "tokenizers/punkt"),
            ("punkt_tab", "tokenizers/punkt_tab"),
        ]

        # Avoid hanging on offline machines: downloads are opt-in.
        allow_download = os.environ.get("COACH_TRY_NLTK_DOWNLOAD", "0") == "1"

        for pkg, resource_path in required_tokenizers:
            try:
                nltk.data.find(resource_path)
                continue
            except LookupError:
                pass

            if not allow_download:
                # Caller can fall back to regex tokenization.
                raise LookupError(
                    "NLTK tokenizer resource missing: "
                    f"{pkg} (looked for {resource_path}). "
                    "To download automatically set COACH_TRY_NLTK_DOWNLOAD=1, "
                    "or run: python -c \"import nltk; nltk.download('" + pkg + "')\""
                )

            ok = False
            try:
                ok = bool(nltk.download(pkg, quiet=True))
            except Exception:
                ok = False

            if ok:
                try:
                    nltk.data.find(resource_path)
                    continue
                except LookupError:
                    pass

            raise LookupError(
                "NLTK tokenizer resource missing and could not be downloaded: "
                f"{pkg} (looked for {resource_path}). "
                "If you're offline, run: python -c \"import nltk; nltk.download('" + pkg + "')\""
            )

        # Tagger is preferred but optional: if it can't be loaded quickly,
        # we fall back to a lightweight heuristic tagger.
        tagger_candidates = [
            ("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng"),
            ("averaged_perceptron_tagger", "taggers/averaged_perceptron_tagger"),
        ]

        _NLTK_TAGGER_READY = False
        for pkg, resource_path in tagger_candidates:
            try:
                nltk.data.find(resource_path)
                _NLTK_TAGGER_READY = True
                break
            except LookupError:
                pass

            if not allow_download:
                continue

            try:
                ok = bool(nltk.download(pkg, quiet=True))
            except Exception:
                ok = False

            if ok:
                try:
                    nltk.data.find(resource_path)
                    _NLTK_TAGGER_READY = True
                    break
                except LookupError:
                    pass

        _NLTK_BASIC_READY = True


def heuristic_pos_tag(tokens: list[str]) -> list[tuple[str, str]]:
    """Very small fallback POS tagger.

    This keeps the app usable when NLTK's perceptron tagger is unavailable or
    slow/hangs on certain machines. It's intentionally minimal: it only aims to
    provide enough signal for `detect_roles()`.
    """

    pronouns = {
        "i", "you", "he", "she", "it", "we", "they",
        "me", "him", "her", "us", "them",
    }
    possessives = {"my", "your", "his", "her", "its", "our", "their"}
    determiners = {"a", "an", "the", "this", "that", "these", "those"}
    preps = {
        # Common prepositions / particles
        "to", "for", "with", "from", "of", "by", "about", "as",
        # Locative-ish prepositions (duplicated here to avoid depending on
        # LOCATIVE_PREPS being defined earlier in the file)
        "in", "on", "at", "into", "onto", "inside", "outside", "within",
        "under", "below", "beneath", "over", "above", "up", "down",
        "behind", "in front", "in front of", "near", "next", "next to",
        "between", "among", "around", "through", "across", "along",
        "toward", "towards", "past", "opposite", "beside", "beyond",
    }

    modals = {
        "will", "would", "can", "could", "shall", "should", "may", "might", "must",
    }
    aux_vbp = {"am", "are", "have", "do"}
    aux_vbz = {"is", "has", "does"}
    aux_vbd = {"was", "were", "had", "did"}

    tagged: list[tuple[str, str]] = []
    for idx, tok in enumerate(tokens):
        lw = tok.lower()
        if lw in possessives:
            tagged.append((tok, "POS"))
        elif lw in pronouns:
            tagged.append((tok, "PRP"))
        elif lw in determiners:
            tagged.append((tok, "DT"))
        elif lw in modals:
            tagged.append((tok, "MD"))
        elif lw in aux_vbp:
            tagged.append((tok, "VBP"))
        elif lw in aux_vbz:
            tagged.append((tok, "VBZ"))
        elif lw in aux_vbd:
            tagged.append((tok, "VBD"))
        elif lw in preps:
            tagged.append((tok, "IN"))
        elif lw.endswith("ing") and len(lw) > 4:
            tagged.append((tok, "VBG"))
        elif lw.endswith("ed") and len(lw) > 3:
            tagged.append((tok, "VBD"))
        elif lw in COMMON_VERBS:
            # Base-form verb candidate (we keep it non-finite by default).
            tagged.append((tok, "VB"))
        elif lw.endswith("s") and len(lw) > 3:
            # Weak heuristic for 3sg present verbs (helps clause splitting and roles).
            # Avoid obvious plurals by requiring a plausible subject before it.
            prev = tokens[idx - 1].lower() if idx > 0 else ""
            if prev in pronouns or prev in determiners:
                tagged.append((tok, "VBZ"))
            else:
                tagged.append((tok, "NN"))
        elif lw.isdigit():
            tagged.append((tok, "CD"))
        elif lw in {".", ",", "!", "?", ";", ":"}:
            tagged.append((tok, "."))
        else:
            tagged.append((tok, "NN"))

    return tagged


def safe_pos_tag(tokens: list[str], timeout_seconds: float = 1.5) -> list[tuple[str, str]]:
    """POS-tag tokens, but fall back if tagger errors or hangs."""

    if not _NLTK_TAGGER_READY:
        return heuristic_pos_tag(tokens)

    result: dict[str, list[tuple[str, str]]] = {}
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            result["tagged"] = pos_tag(tokens)
        except BaseException as e:
            errors.append(e)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout_seconds)

    if t.is_alive() or errors:
        return heuristic_pos_tag(tokens)

    return result.get("tagged", heuristic_pos_tag(tokens))


def ensure_wordnet() -> bool:
    """Ensure the WordNet corpus is available.

    Returns True if WordNet is available, False otherwise.
    We keep this optional so the app can still run offline.
    """

    # IMPORTANT: never block the GUI (or tests) trying to download WordNet.
    # Default behavior is "offline-safe": if it's not already installed, we
    # just return False. You can opt-in to downloads by setting:
    #   COACH_TRY_WORDNET_DOWNLOAD=1

    if nltk is None:
        return False

    try:
        nltk.data.find("corpora/wordnet")
        return True
    except LookupError:
        pass

    if os.environ.get("COACH_TRY_WORDNET_DOWNLOAD", "0") != "1":
        return False

    try:
        ok = bool(nltk.download("wordnet", quiet=True))
    except Exception:
        ok = False

    if not ok:
        return False

    try:
        nltk.data.find("corpora/wordnet")
        return True
    except LookupError:
        return False


def _lemmatize_verb(token: str) -> str:
    """Best-effort verb lemmatization.

    Uses NLTK WordNet lemmatizer only if available; otherwise falls back to the
    surface form.
    """

    lw = str(token).lower()
    if WordNetLemmatizer is None:
        return lw

    global _LEMMATIZER
    try:
        if _LEMMATIZER is None:
            _LEMMATIZER = WordNetLemmatizer()
        return _LEMMATIZER.lemmatize(lw, "v")
    except Exception:
        return lw

# --------------------------------------------------------------------
# TIME EXPRESSIONS
# --------------------------------------------------------------------
TIME_WORDS = {
    "yesterday", "today", "tomorrow",
    "now", "later", "soon", "early", "late",
    "tonight", "in the morning", "in the evening", "in the afternoon",
    "already", "recently", "lately"
}

# --------------------------------------------------------------------
# PLACE (LOCATIVE) PREPOSITIONS
# --------------------------------------------------------------------

LOCATIVE_PREPS = {
    "in",
    "on",
    "at",
    "into",
    "onto",
    "inside",
    "outside",
    "within",
    "around",
    "through",
    "across",
    "near",
    "under",
    "over",
    "above",
    "below",
    "beneath",
    "behind",
    "beside",
    "between",
    "among",
    "before",
    "after",
}

# Common multi-word locative prepositions (best-effort detection)
LOCATIVE_PREP_PHRASES = {
    "in front of",
    "next to",
    "on top of",
    "in the middle of",
}

# --------------------------------------------------------------------
# NORMALIZATION
# --------------------------------------------------------------------
def normalize_text(text: str):
    """
    Lowercase, strip punctuation (except apostrophes),
    collapse whitespace, return list of tokens.
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split()


_TOKEN_RE = re.compile(r"[A-Za-z]+'[A-Za-z]+|[A-Za-z]+|\d+|[.,!?;:]", re.UNICODE)


def fast_tokenize(sentence: str) -> list[str]:
    """Fast, offline-safe tokenizer.

    We use this by default to keep the app responsive without relying on NLTK's
    Punkt models.
    """

    s = str(sentence)
    return _TOKEN_RE.findall(s)


@lru_cache(maxsize=4096)
def _analyze_sentence_cached(sentence: str) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    tokens = fast_tokenize(sentence)
    tagged = heuristic_pos_tag(tokens)
    return tuple(tokens), tuple(tagged)

# --------------------------------------------------------------------
# TOKEN + POS TAGGING
# --------------------------------------------------------------------
def analyze_sentence(sentence: str):
    """
    Returns:
        tokens: list[str]
        tagged: list[(token, POS)]
    """
    sentence = str(sentence)

    use_nltk_tokenizer = os.environ.get("COACH_USE_NLTK_TOKENIZER", "0") == "1"
    use_nltk_tagger = os.environ.get("COACH_USE_NLTK_POS_TAG", "0") == "1"

    # If NLTK isn't installed, ignore any NLTK opt-in flags and use the
    # offline-safe fast path.
    if nltk is None:
        use_nltk_tokenizer = False
        use_nltk_tagger = False

    # Default fast path: cached regex tokenization + heuristic POS tags.
    if not use_nltk_tokenizer and not use_nltk_tagger:
        tokens_t, tagged_t = _analyze_sentence_cached(sentence)
        return list(tokens_t), list(tagged_t)

    # Optional slower path: use NLTK for tokenization and/or tagging.
    tokens = fast_tokenize(sentence)
    if use_nltk_tokenizer:
        ensure_nltk_data()
        from nltk.tokenize import word_tokenize  # local import to avoid hard dependency
        tokens = word_tokenize(sentence)

    if use_nltk_tagger:
        ensure_nltk_data()
        try:
            tagged = pos_tag(tokens) if pos_tag is not None else heuristic_pos_tag(tokens)
        except Exception:
            tagged = heuristic_pos_tag(tokens)
    else:
        tagged = heuristic_pos_tag(tokens)

    return tokens, tagged

# --------------------------------------------------------------------
# ADVANCED ROLE DETECTION
# --------------------------------------------------------------------
COMMON_VERBS = {
    "be", "am", "is", "are", "was", "were",
    "have", "has", "had",
    "do", "does", "did",
    "go", "went",
    "say", "said",
    "see", "saw", "seen",
    "speak", "spoke",
    "tell", "told",
    "come", "came",
    "give", "gave",
    "make", "made",
    "know", "knew",
}


# Minimal irregular mapping to help verb inference when POS tagging is weak.
# (We keep this local to avoid circular imports with verb_mapper.py.)
IRREGULAR_VERB_FORMS = {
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
    "has": "have",
    "had": "have",
    "having": "have",
}

def detect_roles(tagged, lexicon: dict | None = None):
    
    roles = {
        "subject": [],
        "verb": None,
        "object": [],
        "preposition": None,
        "prep_object": [],
        "time": None,
        "place": [],
    }

    def _verb_base_form(v: str | None) -> str:
        if not v:
            return ""
        w = str(v).lower().strip()
        w = IRREGULAR_VERB_FORMS.get(w, w)
        for suf in ("ing", "ed", "es", "s"):
            if w.endswith(suf) and len(w) > len(suf) + 1:
                w = w[: -len(suf)]
                break
        return w

    def _verb_lemma_candidates(w: str) -> list[str]:
        w = (w or "").lower().strip()
        cands = [w] if w else []
        # Very small synonym set to bridge common English verbs to lexicon lemmas.
        # (Avoids pulling in verb_mapper here and keeps this offline-friendly.)
        synonyms = {
            "talk": "speak",
        }
        if w in synonyms and synonyms[w] not in cands:
            cands.append(synonyms[w])
        base = IRREGULAR_VERB_FORMS.get(w)
        if base and base not in cands:
            cands.append(base)
        for suf in ("ing", "ed", "es", "s"):
            if w.endswith(suf) and len(w) > len(suf) + 1:
                stem = w[: -len(suf)]
                if stem and stem not in cands:
                    cands.append(stem)
                if stem in synonyms and synonyms[stem] not in cands:
                    cands.append(synonyms[stem])
                break
        return cands

    def _is_verb_like_token(i: int) -> bool:
        if i < 0 or i >= len(tagged):
            return False
        word, pos = tagged[i]
        lw = word.lower().strip()
        if not lw or not lw.isalpha():
            return False
        if isinstance(pos, str) and pos.startswith("VB"):
            return True
        if isinstance(lexicon, dict) and lexicon:
            for cand in _verb_lemma_candidates(lw):
                if f"to {cand}" in lexicon:
                    return True
        return False

    MOTION_VERBS = {
        "go", "come", "arrive", "leave", "travel", "walk", "run", "drive", "move",
        "fly", "head", "return", "enter", "exit", "reach",
    }

    PERSON_OBJECT_PRONOUNS = {"me", "you", "him", "her", "us", "them"}
    KINSHIP_NOUNS = {
        "mother", "father", "mom", "mum", "dad", "parent",
        "sister", "brother", "son", "daughter", "child", "kid",
        "aunt", "uncle", "cousin", "grandmother", "grandfather", "grandma", "grandpa",
        "wife", "husband", "partner", "friend", "boss", "teacher", "student",
    }

    def _looks_like_person_np(np: str) -> bool:
        words = [w for w in str(np).lower().strip().split() if w]
        if not words:
            return False
        if len(words) == 1 and words[0] in PERSON_OBJECT_PRONOUNS:
            return True
        # my sister / your friend / his mother, etc.
        if len(words) >= 2 and words[0] in {"my", "your", "his", "her", "our", "their", "the"}:
            if words[1] in KINSHIP_NOUNS:
                return True
        # the teacher / the student (often people)
        if len(words) >= 2 and words[0] == "the" and words[1] in KINSHIP_NOUNS:
            return True
        return False

    def _remove_pp_if_promoted_to_place() -> None:
        """Enforce role exclusivity.

        If a PP has been promoted into the `place` role, remove it from
        `preposition/prep_object` so no phrase occupies two roles.
        """

        if not roles.get("place"):
            return

        pre = roles.get("preposition")
        pobjs = roles.get("prep_object")
        if not pre or not pobjs:
            return

        place_phrases = {str(p).strip().lower() for p in (roles.get("place") or []) if str(p).strip()}

        # If our only captured PP is itself locative (in/on/behind/...), then
        # and we already extracted one or more place phrases, drop the PP role
        # entirely to avoid any overlap.
        pre_lw = str(pre).strip().lower()
        if pre_lw in LOCATIVE_PREPS and any(p.startswith(pre_lw + " ") for p in place_phrases):
            roles["preposition"] = None
            roles["prep_object"] = []
            return
        remaining = []
        for po in pobjs:
            po_s = str(po).strip().lower()
            if not po_s:
                continue
            candidate = f"{str(pre).strip().lower()} {po_s}".strip()
            if candidate in place_phrases:
                continue
            remaining.append(str(po).strip())

        roles["prep_object"] = remaining
        if not remaining:
            roles["preposition"] = None

    # --------------------------
    # 0. Detect time adverbs
    # --------------------------
    for word, pos in tagged:
        lw = word.lower()
        if lw in TIME_WORDS and roles["time"] is None:
            roles["time"] = lw

    # --------------------------
    # 1. Try to find main verb via POS tags
    # --------------------------
    verb_index = None
    for i, (word, pos) in enumerate(tagged):
        if pos.startswith("VB"):
            roles["verb"] = word.lower()
            verb_index = i
            break

    # Treat "have to" / "has to" / "had to" as a single verb phrase.
    # This helps map obligation-periphrasis to the lexicon (e.g. "must").
    if (
        verb_index is not None
        and roles.get("verb") in {"have", "has", "had"}
        and verb_index + 1 < len(tagged)
        and tagged[verb_index + 1][0].lower() == "to"
    ):
        roles["verb"] = f"{roles['verb']} to"

    # Treat "have been" / "has been" / "had been" as a copula ("be").
    # Example: "I have been happy" should behave like "I am happy".
    if (
        verb_index is not None
        and roles.get("verb") in {"have", "has", "had"}
        and verb_index + 1 < len(tagged)
        and tagged[verb_index + 1][0].lower() == "been"
    ):
        roles["verb"] = "be"
        # Advance the verb index to the 'been' token so object extraction
        # doesn't mistakenly include it (e.g., "been happy").
        verb_index = verb_index + 1

    # Treat progressive aspect "be + VBG" as the main verb being the VBG.
    # Example: "I am going to school" → verb=going (maps to go).
    if verb_index is not None and roles.get("verb") in {"be", "am", "is", "are", "was", "were"}:
        if verb_index + 1 < len(tagged):
            w2, p2 = tagged[verb_index + 1]
            lw2 = w2.lower()
            if p2 == "VBG" or lw2.endswith("ing"):
                roles["verb"] = lw2
                verb_index = verb_index + 1

    # --------------------------
    # 1b. Fallback: if no VB* found, use a heuristic
    # --------------------------
    if verb_index is None:
        for i, (word, pos) in enumerate(tagged):
            lw = word.lower()
            # if the lemma is a common verb, treat as verb
            lemma_v = _lemmatize_verb(lw)

            if lemma_v in COMMON_VERBS or lw in COMMON_VERBS:
                roles["verb"] = lw
                verb_index = i
                break

    # --------------------------
    # 1c. Lexicon-assisted verb inference (high value)
    # --------------------------
    # If POS tagging is weak (heuristic mode), many base-form verbs may be
    # tagged as NN and we'd fail to find a verb, causing the entire clause to
    # be treated as a subject. If we have the lexicon, we can detect verbs by
    # checking for a "to <lemma>" entry.
    if verb_index is None and isinstance(lexicon, dict) and lexicon:
        # First, detect control/intent patterns like "I want to eat":
        # token_i + "to" + verb → token_i is likely the main verb.
        for i in range(0, len(tagged) - 2):
            w, p = tagged[i]
            lw = w.lower().strip()
            if not lw or not lw.isalpha():
                continue
            if lw in TIME_WORDS or lw in {"and", "or"}:
                continue
            if tagged[i + 1][0].lower() != "to":
                continue
            if _is_verb_like_token(i + 2):
                roles["verb"] = lw
                verb_index = i
                break

        # Otherwise, if the lexicon contains a verb entry for any candidate
        # lemma, treat this token as the verb (even if POS tagged as NN).
        if verb_index is None:
            for i, (word, pos) in enumerate(tagged):
                lw = word.lower().strip()
                if not lw or not lw.isalpha():
                    continue
                if lw in TIME_WORDS:
                    continue
                if lw in {"and", "or"}:
                    continue

                for cand in _verb_lemma_candidates(lw):
                    if f"to {cand}" in lexicon:
                        roles["verb"] = lw
                        verb_index = i
                        break
                if verb_index is not None:
                    break

    # If still nothing -> treat everything as subject, but still try to extract
    # a prepositional phrase (e.g. "to me", "to my sister").
    if verb_index is None:
        subj_raw = []

        for word, pos in tagged:
            lw = word.lower()

            if lw in TIME_WORDS:
                continue

            if pos == "CC":  # preserve coordination
                subj_raw.append("AND")
                continue

            if pos.startswith(("NN", "PRP", "JJ", "DT", "POS")):
                subj_raw.append(lw)

        # split coordinated subjects
        if "AND" in subj_raw:
            group = []
            for tok in subj_raw:
                if tok == "AND":
                    if group:
                        roles["subject"].append(" ".join(group))
                        group = []
                else:
                    group.append(tok)
            if group:
                roles["subject"].append(" ".join(group))
        else:
            if subj_raw:
                roles["subject"].append(" ".join(subj_raw))

        # Best-effort preposition scan across the whole text.
        first_prep_index = None
        for j, (w, p) in enumerate(tagged):
            lw = w.lower()
            if lw == "to" or (isinstance(p, str) and p.startswith("IN")):
                roles["preposition"] = lw
                first_prep_index = j
                break

        if roles["preposition"] is not None and first_prep_index is not None:
            prep_raw = []
            k = first_prep_index + 1
            while k < len(tagged):
                w, p = tagged[k]
                lw = w.lower()
                if lw in TIME_WORDS:
                    k += 1
                    continue

                if p == "CC":
                    prep_raw.append("AND")
                    k += 1
                    continue

                if isinstance(p, str) and p.startswith(("NN", "PRP", "JJ", "DT", "POS")):
                    prep_raw.append(lw)
                    k += 1
                    continue

                k += 1

            if "AND" in prep_raw:
                group = []
                for tok in prep_raw:
                    if tok == "AND":
                        if group:
                            roles["prep_object"].append(" ".join(group))
                            group = []
                    else:
                        group.append(tok)
                if group:
                    roles["prep_object"].append(" ".join(group))
            else:
                if prep_raw:
                    roles["prep_object"].append(" ".join(prep_raw))

        return roles


    # --------------------------
    # 2. SUBJECT (tokens before verb)
    # --------------------------
    subj_raw = []

    # If the sentence begins with a fronted prepositional phrase like
    # "In the house, ...", skip it for subject extraction.
    start_i = 0
    if tagged:
        first_word, first_pos = tagged[0]
        lw0 = first_word.lower()
        if (first_pos.startswith("IN") or lw0 in LOCATIVE_PREPS) and lw0 in LOCATIVE_PREPS:
            for j in range(0, verb_index):
                if tagged[j][0] in {",", ";"}:
                    start_i = j + 1
                    break

    i = start_i
    while i < verb_index:
        word, pos = tagged[i]
        lw = word.lower()

        if lw in TIME_WORDS:
            i += 1
            continue

        if pos == "CC":  # "and"
            subj_raw.append("AND")
            i += 1
            continue

        if pos.startswith(("NN", "PRP", "JJ", "DT", "POS")):
            subj_raw.append(lw)

        i += 1

    # split coordinated subjects
    if "AND" in subj_raw:
        group = []
        for tok in subj_raw:
            if tok == "AND":
                if group:
                    roles["subject"].append(" ".join(group))
                    group = []
            else:
                group.append(tok)
        if group:
            roles["subject"].append(" ".join(group))
    else:
        if subj_raw:
            roles["subject"].append(" ".join(subj_raw))

    # --------------------------
    # 3. OBJECTS (between verb and first preposition / time)
    # --------------------------
    obj_raw = []
    # If we recognized the periphrastic modal "have to", skip the "to" token
    # and allow the following verb (e.g. "go") to be part of the complement.
    starts_with_modal_to = isinstance(roles.get("verb"), str) and roles["verb"].endswith(" to")
    i = verb_index + (2 if starts_with_modal_to else 1)
    first_prep_index = None

    while i < len(tagged):
        word, pos = tagged[i]
        lw = word.lower()

        if lw in TIME_WORDS:
            i += 1
            continue

        # hit preposition -> start of PP, stop scanning objects
        if pos.startswith("IN"):
            roles["preposition"] = lw
            first_prep_index = i
            break

        # Some heuristic taggers will label "to" as a noun (NN).
        # Treat it as a preposition boundary anyway.
        if lw == "to":
            roles["preposition"] = "to"
            first_prep_index = i
            break

        if pos == "CC":
            obj_raw.append("AND")
            i += 1
            continue

        # Allow a verb complement after "have to" (e.g., "go", "do").
        if starts_with_modal_to and pos.startswith("VB"):
            obj_raw.append(lw)
            i += 1
            continue

        if pos.startswith(("NN", "PRP", "JJ", "DT", "POS")):
            obj_raw.append(lw)
            i += 1
            continue

        i += 1

    if "AND" in obj_raw:
        group = []
        for tok in obj_raw:
            if tok == "AND":
                if group:
                    roles["object"].append(" ".join(group))
                    group = []
            else:
                group.append(tok)
        if group:
            roles["object"].append(" ".join(group))
    else:
        if obj_raw:
            roles["object"].append(" ".join(obj_raw))

    # --------------------------
    # 4. PREPOSITIONAL OBJECT(S)
    # --------------------------
    if roles["preposition"] is not None and first_prep_index is not None:
        prep_raw = []
        i = first_prep_index + 1
        while i < len(tagged):
            word, pos = tagged[i]
            lw = word.lower()

            # Stop if we hit a new preposition (e.g., "in the house on the shelf").
            # Place extraction handles multiple locative PPs separately.
            if pos.startswith("IN") or lw == "to":
                break

            if lw in TIME_WORDS:
                i += 1
                continue

            if pos == "CC":
                prep_raw.append("AND")
                i += 1
                continue

            if pos.startswith(("NN", "PRP", "JJ", "DT", "POS")):
                prep_raw.append(lw)
                i += 1
                continue

            i += 1

        if "AND" in prep_raw:
            group = []
            for tok in prep_raw:
                if tok == "AND":
                    if group:
                        roles["prep_object"].append(" ".join(group))
                        group = []
                else:
                    group.append(tok)
            if group:
                roles["prep_object"].append(" ".join(group))
        else:
            if prep_raw:
                roles["prep_object"].append(" ".join(prep_raw))

        # Best-effort: recognize destination phrases "to <NP>" as PLACE,
        # but only when it is *not* an infinitival marker and the verb is motion.
        # Examples (should become place):
        #   "I am going to school." / "She went to Paris."
        # Examples (should NOT become place):
        #   "I want to eat." / "I have to go." / "to go" as complement
        if (
            roles.get("preposition") == "to"
            and roles.get("prep_object")
            and not (isinstance(roles.get("verb"), str) and roles["verb"].endswith(" to"))
        ):
            next_pos = None
            if first_prep_index + 1 < len(tagged):
                next_pos = tagged[first_prep_index + 1][1]
            is_infinitive_to = isinstance(next_pos, str) and next_pos.startswith("VB")

            base_v = _verb_base_form(roles.get("verb"))
            if (not is_infinitive_to) and base_v in MOTION_VERBS:
                new_prep_objects: list[str] = []
                for po in roles["prep_object"]:
                    po = (po or "").strip()
                    if po:
                        # Do not treat "to me/you/my sister" as place; keep it as
                        # a prepositional object (recipient/beneficiary) instead.
                        if not _looks_like_person_np(po):
                            roles["place"].append(f"to {po}")
                            # Enforce exclusivity: promoted destination can't also
                            # remain a prep_object.
                            continue
                    if po:
                        new_prep_objects.append(po)

                roles["prep_object"] = new_prep_objects
                if not roles["prep_object"]:
                    roles["preposition"] = None

                # Enforce exclusivity: if we promoted "to <NP>" into place,
                # remove it from prep_object.
                _remove_pp_if_promoted_to_place()

    # --------------------------
    # 5. PLACE PHRASES (best-effort)
    # --------------------------
    # Collect locative prepositional phrases.
    # Examples: "in the house", "on the shelf", "behind the curtain".
    #
    # Also handle fronted locatives like: "In the house, I am happy.".
    if verb_index is not None and len(tagged) >= 1:
        first_word, first_pos = tagged[0]
        lw0 = first_word.lower()
        if (first_pos.startswith("IN") or lw0 in LOCATIVE_PREPS) and lw0 in LOCATIVE_PREPS:
            i0 = 0

            phrase_prep0 = None
            if i0 + 2 < len(tagged):
                w2 = tagged[i0 + 1][0].lower()
                w3 = tagged[i0 + 2][0].lower()
                tri = f"{lw0} {w2} {w3}"
                if tri in LOCATIVE_PREP_PHRASES:
                    phrase_prep0 = tri
            if phrase_prep0 is None and i0 + 1 < len(tagged):
                w2 = tagged[i0 + 1][0].lower()
                bi = f"{lw0} {w2}"
                if bi in LOCATIVE_PREP_PHRASES:
                    phrase_prep0 = bi
            if phrase_prep0 is None:
                phrase_prep0 = lw0

            prep_words0 = phrase_prep0.split()
            i0 += len(prep_words0)
            obj_words0: list[str] = []
            while i0 < len(tagged) and i0 < verb_index:
                w, p = tagged[i0]
                lw2 = w.lower()
                if lw2 in {",", ".", ";", ":"}:
                    break
                if p == "CC":
                    break
                if p.startswith("IN") and lw2 in LOCATIVE_PREPS:
                    break
                if p.startswith(("NN", "PRP", "JJ", "DT", "POS")):
                    obj_words0.append(lw2)
                    i0 += 1
                    continue
                i0 += 1

            if obj_words0:
                roles["place"].append(f"{phrase_prep0} {' '.join(obj_words0)}")

    # Collect locative prepositional phrases anywhere after the main verb.
    if verb_index is not None:
        i = verb_index + 1
        while i < len(tagged):
            word, pos = tagged[i]
            lw = word.lower()

            # Detect multi-word locative preps by looking ahead.
            phrase_prep = None
            if i + 2 < len(tagged):
                w2 = tagged[i + 1][0].lower()
                w3 = tagged[i + 2][0].lower()
                tri = f"{lw} {w2} {w3}"
                if tri in LOCATIVE_PREP_PHRASES:
                    phrase_prep = tri
            if phrase_prep is None and i + 1 < len(tagged):
                w2 = tagged[i + 1][0].lower()
                bi = f"{lw} {w2}"
                if bi in LOCATIVE_PREP_PHRASES:
                    phrase_prep = bi

            # Single-word locative preposition
            if phrase_prep is None and (pos.startswith("IN") or lw in LOCATIVE_PREPS):
                if lw in LOCATIVE_PREPS:
                    phrase_prep = lw

            if phrase_prep:
                # Advance index past the prep words
                prep_words = phrase_prep.split()
                i += len(prep_words)

                obj_words = []
                while i < len(tagged):
                    w, p = tagged[i]
                    lw2 = w.lower()
                    # stop at conjunction or new preposition
                    if p.startswith("IN") and lw2 in LOCATIVE_PREPS:
                        break
                    if p == "CC":
                        break
                    if lw2 in TIME_WORDS:
                        i += 1
                        continue
                    if p.startswith(("NN", "PRP", "JJ", "DT", "POS")):
                        obj_words.append(lw2)
                        i += 1
                        continue
                    # Skip punctuation etc.
                    i += 1

                if obj_words:
                    roles["place"].append(f"{phrase_prep} {' '.join(obj_words)}")
                continue

            # No locative preposition recognized at this token; advance.
            i += 1

        # Final exclusivity cleanup: if a PP has been promoted into place,
        # remove it from preposition/prep_object.
        _remove_pp_if_promoted_to_place()

    return roles
