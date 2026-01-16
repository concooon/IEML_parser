import re
import json
from pathlib import Path
from collections import defaultdict

def normalize_phrase(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s

def parse_flat_lexicon(text: str):
    english_to_ieml = {}
    ieml_to_english = defaultdict(list)

    # Match patterns like "phrase = CODE"
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("="):
            continue

        m = re.match(r"(.+?)\s*=\s*([A-Za-z0-9:\.\'\-,]+)", line)
        if not m:
            continue

        phrase = normalize_phrase(m.group(1))
        code = m.group(2).strip()

        english_to_ieml[phrase] = code
        ieml_to_english[code].append(phrase)

    return english_to_ieml, ieml_to_english

def main():
    input_file = "lexicon.txt"  # your flat file
    out_en_json = "lexicon.json"
    out_rev_json = "reverse_lexicon.json"

    print(f"📘 Reading {input_file} ...")
    text = Path(input_file).read_text(encoding="utf-8", errors="ignore")

    english_to_ieml, ieml_to_english = parse_flat_lexicon(text)

    print(f"✅ Parsed {len(english_to_ieml)} English entries.")
    print(f"✅ Parsed {len(ieml_to_english)} unique IEML codes.")

    Path(out_en_json).write_text(json.dumps(english_to_ieml, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(out_rev_json).write_text(json.dumps(ieml_to_english, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"💾 Saved {out_en_json} and {out_rev_json}")

if __name__ == "__main__":
    main()
