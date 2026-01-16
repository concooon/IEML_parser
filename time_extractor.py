# time_extractor.py
import re


# Single-word explicit time expressions
TIME_WORDS = {
    "yesterday", "today", "tomorrow",
    "now", "soon", "later", "tonight",
    "morning", "afternoon", "evening", "night",
    "already", "recently", "lately"
}

# Multi-word fixed expressions
FIXED_TIME_PHRASES = [
    "last night", "last week", "last year",
    "next week", "next year",
    "this morning", "this afternoon", "this evening",
    "at night", "at noon", "at dawn",
    "in the morning", "in the evening", "in the afternoon",
    "for a long time", "for a short time",
    "over the weekend", "during the night"
]

# numeric patterns like:
#   “two days ago”, “3 years later”, “five months before”
NUMERIC_TIME_RE = re.compile(
    r"((\d+|\w+)\s+(day|days|week|weeks|month|months|year|years)\s+(ago|later|before))"
)

# For spelled-out numbers
NUMBER_WORDS = r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"


NUMERIC_WORD_TIME_RE = re.compile(
    rf"(({NUMBER_WORDS})\s+(day|days|week|weeks|month|months|year|years)\s+(ago|later|before))"
)


def extract_time_expression(tokens):
    """
    Detects and returns:
        (time_phrase, remaining_tokens)
    If no time expression exists, returns (None, tokens).
    """

    text = " ".join(tokens).lower()

    # ============================
    # 1. Look for fixed multi-word phrases
    # ============================
    for phrase in FIXED_TIME_PHRASES:
        if phrase in text:
            return phrase, _remove_phrase(tokens, phrase)

    # ============================
    # 2. Numeric expressions
    # ============================
    m = NUMERIC_TIME_RE.search(text)
    if m:
        phrase = m.group(1)
        return phrase, _remove_phrase(tokens, phrase)

    m = NUMERIC_WORD_TIME_RE.search(text)
    if m:
        phrase = m.group(1)
        return phrase, _remove_phrase(tokens, phrase)

    # ============================
    # 3. Single-word time markers
    # ============================
    for i, t in enumerate(tokens):
        if t.lower() in TIME_WORDS:
            return t, tokens[:i] + tokens[i+1:]

    return None, tokens



def _remove_phrase(tokens, phrase):
    """
    Removes a multi-word phrase from a list of tokens.
    """
    phrase_tokens = phrase.split()
    n = len(phrase_tokens)
    lowered = [t.lower() for t in tokens]

    for i in range(len(tokens) - n + 1):
        if lowered[i:i+n] == phrase_tokens:
            return lowered[:i] + lowered[i+n:]

    return lowered
