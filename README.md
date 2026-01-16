# Coach — IEML Translator (GUI)

This repository contains a Python desktop app that translates **English → IEML** (best-effort) and can also do **IEML → English** explanations using a reverse lexicon.

The core idea is:
- tokenize + POS-tag (NLTK if available, otherwise a fast heuristic)
- split input into clauses conservatively
- detect simple semantic roles (subject / verb / object / time / place)
- compose a structured IEML output, with a “flat” fallback matcher

## Features

- **EN → IEML** with:
	- clause splitting (only at new finite verbs)
	- basic role detection (subject/verb/object + time/place + prepositional phrases)
	- coordination expansion (e.g., “me and you eat apples” → two clauses)
	- possession handling (e.g., have/has/had treated as POSSESS semantics)
- **Two output formats**:
	- **Flat**: linear join of lexicon lookups
	- **USL sentence**: a readable 9-role sentence-like structure
- **IEML → EN** via `reverse_lexicon.json` (or derived automatically from `lexicon.json`)
- Optional “unknown token” suggestions (difflib-based)

## Quick start

### 1) Requirements

- Python 3.10+ recommended
- Tkinter (usually bundled, but on some Linux distros you must install it)

On Debian/Ubuntu, if you get `ModuleNotFoundError: No module named 'tkinter'`:

```bash
sudo apt-get install python3-tk
```

NLTK is **optional** (the app runs without it by default).

### 2) Run the GUI

From the repo directory:

```bash
python3 app_gui.py
```

The app looks for these files next to `app_gui.py`:
- `lexicon.json` (required for EN → IEML)
- `reverse_lexicon.json` (optional; used for IEML → EN)

If `reverse_lexicon.json` is missing, the app derives a best-effort reverse mapping from `lexicon.json`.

## Lexicon files

The translator relies on a forward dictionary:

```text
{ "english phrase": "IEML-CODE", ... }
```

This repo already includes:
- `lexicon.json`
- `reverse_lexicon.json`
- `lexicon.txt` (human-readable export)
- `raw_lexicon.txt` (source-style lexicon format)

### Regenerating `lexicon.json` / `reverse_lexicon.json`

If you edit `raw_lexicon.txt` and want to rebuild:

```bash
python3 convert_lexicon.py
```

If you instead maintain a simple `lexicon.txt` with lines like `phrase = CODE`:

```bash
python3 convert_flat.py
```

## Environment variables (optional tuning)

The GUI is designed to be responsive even on machines without NLTK data.

- `COACH_TRY_NLTK_DOWNLOAD=1`
	- Allow automatic `nltk.download(...)` attempts if tokenizer/tagger resources are missing.
- `COACH_USE_NLTK_TOKENIZER=1`
	- Prefer NLTK tokenization when available.
- `COACH_USE_NLTK_POS_TAG=1`
	- Prefer NLTK POS tagging when available.
- `COACH_ENABLE_SUGGESTIONS=1` (default)
	- Enable difflib suggestions for unknown tokens.
- `COACH_ALLOW_SLOW_SUGGESTIONS=1`
	- Allow suggestions even when the lexicon is very large.
- `COACH_MAX_UNKNOWN_TOKENS=20`
	- Limit the number of unknown items shown per clause.

Example:

```bash
COACH_TRY_NLTK_DOWNLOAD=1 COACH_USE_NLTK_POS_TAG=1 python3 app_gui.py
```

## Project layout (high level)

- `app_gui.py` — Tkinter GUI, lexicon loading, EN→IEML and IEML→EN pipelines
- `grammar_utils.py` — tokenization, POS tagging (NLTK optional), role detection heuristics
- `clause_splitter.py` — conservative clause splitting based on finite verbs
- `greedy_matcher.py` — greedy phrase matching + lemma/phrasal verb helpers
- `ieml_compose.py` — role-aware composition (supports coordination expansion)
- `semantic_composer.py` — semantic composition (POSSESS/MODIFY) used by ordered output
- `ieml_sentence.py` — USL-style 9-role sentence formatter
- `translation_utils.py` — legacy wrapper API around the newer matcher/composer
