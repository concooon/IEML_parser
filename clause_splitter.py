# clause_splitter.py
#
# Safe clause splitter:
# Splits ONLY when a new finite verb appears.
# Coordinated noun phrases will NOT be split.

from grammar_utils import analyze_sentence

def is_finite_verb(pos):
    # In full NLTK tagging, finite verbs are typically VBD/VBP/VBZ, plus modals (MD).
    # We intentionally do NOT treat "VB" as finite because it causes massive
    # over-splitting in heuristic tagging mode.
    return pos in ("VBD", "VBP", "VBZ", "MD")

def split_clauses(sentence: str):
    """
    Split into clauses ONLY at new finite verbs.
    Handles coordinated subjects & objects correctly.
    """
    _, tagged = analyze_sentence(sentence)

    clauses = []
    current = []

    found_main_verb = False

    for tok, pos in tagged:

        # A NEW finite verb → start new clause
        if is_finite_verb(pos):
            if found_main_verb:
                # finalize previous clause
                clauses.append(" ".join(current).strip())
                current = []
            found_main_verb = True

        current.append(tok)

    # add final clause
    if current:
        clauses.append(" ".join(current).strip())

    return clauses
