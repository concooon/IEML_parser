# compose_utils.py
#
# Simple, flat IEML composition used as a fallback.
# It does NOT use grammar; it just looks up each token/phrase.

from typing import List, Dict
from greedy_matcher import lookup_word


def compose_ieml(tokens: List[str], lexicon: Dict[str, str]):
    """
    Fallback translator: for each surface token/phrase,
    try to find an IEML code and join them linearly.

    Returns:
        codes_list: list of codes or "[UNKNOWN:token]" placeholders
        ieml_str  : "code1 * code2 * ..."
    """
    codes: List[str] = []

    for tok in tokens:
        code = lookup_word(tok, lexicon)
        if code is None:
            codes.append(f"[UNKNOWN:{tok}]")
        else:
            codes.append(code)

    ieml_str = " * ".join(codes) if codes else ""
    return codes, ieml_str
