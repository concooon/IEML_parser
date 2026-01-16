import re
import json
from collections import defaultdict
from pathlib import Path


def normalize_phrase(s: str) -> str:
    """Normalize English phrase for consistent matching."""
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def strip_comments(text: str) -> str:
    """Remove // comments safely."""
    out_lines = []
    for line in text.splitlines():
        if "//" in line:
            line = line.split("//", 1)[0]
        out_lines.append(line)
    return "\n".join(out_lines)


# --- Improved regexes ---
# IMPORTANT: the raw lexicon contains many block types (including @auxiliary).
# If we don't split on them, one block can accidentally absorb multiple
# @auxiliary entries, causing their English glosses to be mapped to the wrong
# IEML code (typically the preceding @rootparadigm code).
BLOCK_START_RE = re.compile(
    r"^\s*@(?:node|inflection|entry|rootparadigm|auxiliary)\b",
    re.IGNORECASE | re.MULTILINE,
)
CODE_RE = re.compile(r'#?"([^"\n]+)"', re.IGNORECASE)
EN_LINE_RE = re.compile(r"^\s*en\s*:\s*([^\n]+?)\s*$", re.IGNORECASE | re.MULTILINE)
CLASS_RE = re.compile(r"^\s*class\s*:\s*([A-Za-z]+)\s*$", re.IGNORECASE | re.MULTILINE)


def split_blocks(text: str):
    """Yield text blocks beginning with @node / @inflection / etc."""
    starts = list(BLOCK_START_RE.finditer(text))
    for i, m in enumerate(starts):
        start = m.start()
        end = starts[i + 1].start() if i + 1 < len(starts) else len(text)
        yield text[start:end]


def parse_lexicon(text: str):
    """Parse the raw lexicon text."""
    text = strip_comments(text)
    english_to_ieml = {}
    ieml_to_english = defaultdict(list)
    categories = defaultdict(list)

    blocks = list(split_blocks(text))
    for block in blocks:
        block = block.strip()
        if not block:
            continue

        # Find first quoted string that looks like an IEML code
        code_match = CODE_RE.search(block)
        if not code_match:
            continue
        code = code_match.group(1).strip()

        # Extract class/category if present
        class_m = CLASS_RE.search(block)
        category = class_m.group(1).upper() if class_m else "UNCATEGORIZED"

        # Find all English entries
        en_lines = EN_LINE_RE.findall(block)
        for phrase_raw in en_lines:
            phrase = normalize_phrase(phrase_raw)
            if phrase and phrase not in english_to_ieml:
                english_to_ieml[phrase] = code
            ieml_to_english[code].append(phrase)
            categories[category].append((phrase, code))

    return english_to_ieml, ieml_to_english, categories


def main():
    input_file = "raw_lexicon.txt"
    out_en_json = "lexicon.json"
    out_rev_json = "reverse_lexicon.json"
    out_txt = "lexicon.txt"

    print(f"📘 Reading {input_file} ...")
    raw = Path(input_file).read_text(encoding="utf-8", errors="ignore")

    english_to_ieml, ieml_to_english, categories = parse_lexicon(raw)
    max_phrase_len = max((len(k.split()) for k in english_to_ieml.keys()), default=1)

    print(f"✅ Parsed {len(english_to_ieml)} English entries.")
    print(f"✅ Parsed {len(ieml_to_english)} unique IEML codes.")
    print(f"✅ Max phrase length = {max_phrase_len}")

    # Save JSON
    Path(out_en_json).write_text(json.dumps(english_to_ieml, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(out_rev_json).write_text(json.dumps(ieml_to_english, ensure_ascii=False, indent=2), encoding="utf-8")

    # Human-readable txt
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(f"# Entries: {len(english_to_ieml)}\n")
        f.write(f"# Unique codes: {len(ieml_to_english)}\n\n")
        for cat in sorted(categories.keys()):
            f.write(f"===== {cat} =====\n")
            for phrase, code in sorted(categories[cat], key=lambda x: x[0]):
                f.write(f"{phrase} = {code}\n")
            f.write("\n")

    print(f"💾 Saved {out_en_json}, {out_rev_json}, and {out_txt}")


if __name__ == "__main__":
    main()
