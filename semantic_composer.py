# semantic_composer.py

from greedy_matcher import lookup_word

POSSESSION_OPERATOR = "POSSESS"
MODIFIER_OPERATOR = "MODIFY"


def compose_semantic(role, lexicon):
    """
    Compose IEML semantics from a parsed role structure.

    Rules:
    - Possession phrases (my mother, my animal) are always POSSESS(x,y)
    - Lexicon words return IEML codes
    - Missing words remain as plain text (no placeholders)
    """

    details = []
    parts = []

    def resolve_word(word: str) -> str:
        """Return IEML code if known, else the original word."""
        code = lookup_word(word, lexicon)
        return code if code else word

    def resolve_phrase(phrase: str) -> str:
        """Resolve a phrase.

        Prefer whole-phrase lookup (supports lexicon entries like "have to").
        Fallback to word-by-word resolution.
        """
        phrase = (phrase or "").strip()
        if not phrase:
            return ""
        whole = lookup_word(phrase, lexicon)
        if whole:
            return whole
        return " ".join(resolve_word(w) for w in phrase.split())

    subject = role.get("subject")
    verb = role.get("verb")
    obj = role.get("object")
    possessor = role.get("possessor")
    possessed = role.get("possessed")
    adjective = role.get("adjective")
    noun = role.get("noun")
    time_word = role.get("time")
    place_list = role.get("place")
    preposition = role.get("preposition")
    prep_objects = role.get("prep_object")

    # --- HAVE → POSSESSION (high-value special case) ---
    # If the lexicon doesn't contain a standalone "have", treat "X have Y"
    # as POSSESS(X,Y). This avoids leaving the verb as plain text.
    if subject and verb and obj:
        v = str(verb).lower().strip()
        if v in {"have", "has", "had", "having"}:
            possessor_code = resolve_phrase(str(subject))
            possessed_code = resolve_phrase(str(obj))
            possession = f"{POSSESSION_OPERATOR}({possessor_code},{possessed_code})"
            return possession, [("Possession", f"{subject} {verb} {obj}", possession)]

    # --- SUBJECT ---
    if subject:
        subj_code = resolve_phrase(subject)
        parts.append(subj_code)
        details.append(("Subject", subject, subj_code))

    # --- VERB ---
    if verb:
        verb_code = resolve_phrase(verb)
        parts.append(verb_code)
        details.append(("Verb", verb, verb_code))

    # --- POSSESSION ---
    if possessor and possessed:
        possessor_code = resolve_phrase(possessor)
        possessed_code = resolve_phrase(possessed)

        possession = f"{POSSESSION_OPERATOR}({possessor_code},{possessed_code})"
        parts.append(possession)

        details.append((
            "Possession",
            f"{possessor} {possessed}",
            possession
        ))

    # --- ADJECTIVE–NOUN ---
    elif adjective and noun:
        adj_code = resolve_phrase(adjective)
        noun_code = resolve_phrase(noun)

        modified = f"{MODIFIER_OPERATOR}({noun_code},{adj_code})"
        parts.append(modified)

        details.append((
            "Modifier",
            f"{adjective} {noun}",
            modified
        ))

    # --- OBJECT ---
    elif obj:
        obj_code = resolve_phrase(obj)
        parts.append(obj_code)
        details.append(("Object", obj, obj_code))

    # --- FALLBACK ---
    if not parts:
        parts.append("∅")
        details.append(("Empty", "", "∅"))

    # --- TIME (append) ---
    if time_word:
        t_code = resolve_phrase(str(time_word))
        if t_code:
            parts.append(t_code)
            details.append(("Time", str(time_word), t_code))

    # --- PLACE / PP (append) ---
    if place_list:
        if not isinstance(place_list, list):
            place_items = [place_list]
        else:
            place_items = place_list
        for p in place_items:
            p = str(p).strip()
            if not p:
                continue
            p_code = resolve_phrase(p)
            if p_code:
                parts.append(p_code)
                details.append(("Place", p, p_code))
    elif preposition and prep_objects:
        # If we didn't extract a place role, still preserve a PP like "to school".
        if not isinstance(prep_objects, list):
            prep_objects = [prep_objects]
        for objp in prep_objects:
            phrase = (str(preposition).strip() + " " + str(objp).strip()).strip()
            if not phrase:
                continue
            p_code = resolve_phrase(phrase)
            if p_code:
                parts.append(p_code)
                details.append(("PP", phrase, p_code))

    composed = " ".join(parts)
    return composed, details
