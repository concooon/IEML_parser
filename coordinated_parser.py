# coordinated_parser.py

import re

COORD_WORDS = {"and", "or", "nor"}

def extract_coordinated_list(words, start_index):
    """
    Given token list and an index pointing to the first noun,
    extract a coordinated list:
        mother and father and sister
    Returns:
        (["mother", "father", "sister"], next_index)
    """

    items = []
    i = start_index

    # first noun
    if i < len(words):
        items.append(words[i])
        i += 1

    # look for "and <noun>" repeatedly
    while i < len(words) - 1:
        w = words[i].lower()
        nxt = words[i + 1]

        if w in COORD_WORDS:
            # next item is a noun-like token
            items.append(nxt)
            i += 2
        else:
            break

    return items, i
