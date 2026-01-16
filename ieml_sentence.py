from __future__ import annotations

"""ieml_sentence.py

A best-effort formatter for IEML *sentence* (USL) structure inspired by:
https://intlekt.io/phrases/

This does not attempt full IEML grammar (inflections, prepositions paradigms,
semantic accents). Instead, it:
- places the main verb/noun into role 0 (root)
- places subject into role 1 (initiator)
- places object into role 2 (interactant)
- places time marker into role 5
- places prepositional phrases into role 6 (place) when they look locative
- supports POSSESS(...) / MODIFY(...) outputs in role 8 (manner) when present

Output is a readable, deterministic 9-role parenthesized form.
"""

import re
from typing import Dict, Tuple, List

from greedy_matcher import lookup_word


_LOCATIVE_PREPS = {
    "in",
    "at",
    "on",
    "into",
    "onto",
    "inside",
    "outside",
    "under",
    "over",
    "above",
    "below",
    "near",
    "within",
    "around",
    "through",
    "across",
    "beneath",
    "behind",
    "beside",
    "between",
    "among",
    "next",
}

_TEMPORAL_PREPS = {"before", "after", "during", "since", "until"}


def _norm(s: str | None) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _resolve_phrase(phrase: str | None, lexicon: Dict[str, str]) -> str:
    phrase = _norm(phrase)
    if not phrase:
        return "∅"

    whole = lookup_word(phrase, lexicon)
    if whole:
        return whole

    parts: List[str] = []
    for w in phrase.split():
        code = lookup_word(w, lexicon)
        parts.append(code if code else w)
    return " ".join(parts) if parts else "∅"


def build_usl_sentence_for_roles(
    roles: Dict,
    lexicon: Dict[str, str],
) -> Tuple[str, list]:
    """Build a single 9-role sentence string.

    Returns:
      (sentence_str, details)
    """

    subject = roles.get("subject")
    verb = roles.get("verb")
    obj = roles.get("object")
    time_marker = roles.get("time")

    preposition = roles.get("preposition")
    prep_object = roles.get("prep_object")
    place_phrases = roles.get("place")

    # Normalize possibly-list roles
    if isinstance(subject, list):
        subject = " AND ".join(str(s) for s in subject if s)
    if isinstance(obj, list):
        obj = " AND ".join(str(o) for o in obj if o)
    if isinstance(prep_object, list):
        prep_object = " AND ".join(str(o) for o in prep_object if o)

    subj_s = _norm(str(subject) if subject else "")
    verb_s = _norm(str(verb) if verb else "")
    obj_s = _norm(str(obj) if obj else "")

    details = []

    # Special-case: possession via have/has/had
    manner = "∅"
    root = "∅"

    if subj_s and verb_s in {"have", "has", "had", "having"} and obj_s:
        possessor_code = _resolve_phrase(subj_s, lexicon)
        possessed_code = _resolve_phrase(obj_s, lexicon)
        manner = f"POSSESS({possessor_code},{possessed_code})"
        details.append(("Manner", f"{subj_s} {verb_s} {obj_s}", manner))
    else:
        root = _resolve_phrase(verb_s, lexicon) if verb_s else "∅"

    initiator = _resolve_phrase(subj_s, lexicon) if subj_s else "∅"
    interactant = _resolve_phrase(obj_s, lexicon) if obj_s else "∅"

    # Time role
    time_role = _resolve_phrase(str(time_marker) if time_marker else "", lexicon) if time_marker else "∅"

    # Place / temporal prepositional roles
    place_role = "∅"
    time_prep_role = ""

    def _format_prep_phrase(phrase: str) -> tuple[str | None, str | None]:
        """Return (place_fragment, time_fragment) for a prep phrase string."""
        p = _norm(phrase)
        if not p:
            return None, None
        toks = p.split()
        if not toks:
            return None, None
        prep = toks[0]
        rest = " ".join(toks[1:]).strip()
        obj_code = _resolve_phrase(rest, lexicon) if rest else "∅"
        if prep in _LOCATIVE_PREPS:
            return f"*{prep} {obj_code}", None
        if prep in _TEMPORAL_PREPS:
            return None, f"*{prep} {obj_code}"
        return None, None

    # Prefer explicit place_phrases from role detection (may contain multiple PPs)
    if isinstance(place_phrases, list) and place_phrases:
        place_frags = []
        for ph in place_phrases:
            pf, tf = _format_prep_phrase(str(ph))
            if tf and not time_prep_role:
                time_prep_role = tf
            if pf:
                place_frags.append(pf)
        if len(place_frags) == 1:
            place_role = place_frags[0]
        elif len(place_frags) > 1:
            place_role = "&and [ " + " ".join(place_frags) + " ]"
    else:
        # Fallback to legacy single-preposition fields
        prep_s = _norm(str(preposition) if preposition else "")
        prep_obj_s = _norm(str(prep_object) if prep_object else "")
        if prep_s and prep_obj_s:
            obj_code = _resolve_phrase(prep_obj_s, lexicon)
            if prep_s in _LOCATIVE_PREPS:
                place_role = f"*{prep_s} {obj_code}"
            elif prep_s in _TEMPORAL_PREPS:
                time_prep_role = f"*{prep_s} {obj_code}"

    # If we found a temporal PP, prefer it in time role.
    if time_prep_role:
        time_role = time_prep_role

    # If manner not set by possession, leave ∅ (future: adverbs/adjuncts)

    # Root fallback
    if root == "∅" and verb_s and manner == "∅":
        root = _resolve_phrase(verb_s, lexicon)

    # 9 roles: 0..8
    # 0 root, 1 initiator, 2 interactant, 3 recipient, 4 cause, 5 time, 6 place, 7 intention, 8 manner
    labeled = [
        f"0 root {root}",
        f"1 initiator {initiator}",
        f"2 interactant {interactant}",
        "3 recipient ∅",
        "4 cause ∅",
        f"5 time {time_role}",
        f"6 place {place_role}",
        "7 intention ∅",
        f"8 manner {manner}",
    ]

    # Format: (0 root ...,1 initiator ...,...,8 manner ...).
    # Using explicit role labels keeps this readable even when IEML codes contain punctuation.
    formatted = "(" + ", ".join(labeled) + ")."

    return formatted, details
