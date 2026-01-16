from typing import Dict, List, Tuple
from semantic_composer import compose_semantic
from ieml_sentence import build_usl_sentence_for_roles


# ============================================================
# Helpers
# ============================================================

def _ensure_list(x):
    """Normalize role value to list[str]."""
    if x is None:
        return []
    if isinstance(x, list):
        return x
    return [x]


def _expand_roles_cartesian(roles: Dict[str, List[str]]):
    """
    Expand coordinated roles into independent role dictionaries.

    Example:
        subject = ["me", "you"]
        verb = ["eat"]
        object = ["apple"]

    → 2 clauses:
        me eat apple
        you eat apple
    """
    subjects = _ensure_list(roles.get("subject"))
    verbs = _ensure_list(roles.get("verb"))
    objects = _ensure_list(roles.get("object"))

    # Default fallbacks
    if not verbs:
        verbs = [None]

    expanded = []

    for s in subjects or [None]:
        for v in verbs:
            for o in objects or [None]:
                expanded.append({
                    "subject": s,
                    "verb": v,
                    "object": o,
                    # Preserve other roles without cartesian expansion
                    "preposition": roles.get("preposition"),
                    "prep_object": roles.get("prep_object"),
                    "time": roles.get("time"),
                    "place": roles.get("place"),
                })

    return expanded


# ============================================================
# MAIN ENTRY
# ============================================================

def build_ordered_ieml(
    roles: Dict[str, List[str]],
    lexicon: Dict[str, str],
) -> Tuple[str, list]:
    """
    Build ordered IEML with proper coordination expansion.

    Returns:
        - combined IEML string
        - flattened semantic debug details
    """

    # Normalize all roles to lists
    norm_roles = {
        "subject": _ensure_list(roles.get("subject")),
        "verb": roles.get("verb"),
        "object": _ensure_list(roles.get("object")),
        "preposition": roles.get("preposition"),
        "prep_object": _ensure_list(roles.get("prep_object")),
        "time": roles.get("time"),
        "place": _ensure_list(roles.get("place")),
    }

    expanded_roles = _expand_roles_cartesian(norm_roles)

    composed_clauses = []
    all_details = []

    for r in expanded_roles:
        composed, details = compose_semantic(r, lexicon)
        if composed:
            composed_clauses.append(composed)
        all_details.extend(details)

    # Join expanded clauses with AND (default semantics)
    final_ieml = " AND ".join(composed_clauses)

    return final_ieml, all_details


def build_usl_sentence(
    roles: Dict[str, List[str]],
    lexicon: Dict[str, str],
) -> Tuple[str, list]:
    """Build a best-effort 9-role IEML sentence (USL) string.

    If coordination expansion produces multiple clauses, join them with
    a commutative junction: &and [ s1 s2 ... ]
    """

    norm_roles = {
        "subject": _ensure_list(roles.get("subject")),
        "verb": roles.get("verb"),
        "object": _ensure_list(roles.get("object")),
        "preposition": roles.get("preposition"),
        "prep_object": _ensure_list(roles.get("prep_object")),
        "time": roles.get("time"),
        "place": _ensure_list(roles.get("place")),
    }

    expanded_roles = _expand_roles_cartesian(norm_roles)

    sentences = []
    all_details = []
    for r in expanded_roles:
        s, details = build_usl_sentence_for_roles(r, lexicon)
        if s:
            sentences.append(s)
        all_details.extend(details)

    if not sentences:
        return "(∅, ∅, ∅, ∅, ∅, ∅, ∅, ∅, ∅).", all_details

    if len(sentences) == 1:
        return sentences[0], all_details

    return "&and [ " + " ".join(sentences) + " ]", all_details
