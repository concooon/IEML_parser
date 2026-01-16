import json
import difflib
import os
import re
import tkinter as tk
from tkinter import scrolledtext, filedialog
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from grammar_utils import analyze_sentence, normalize_text, detect_roles
from clause_splitter import split_clauses
from greedy_matcher import greedy_match
from compose_utils import compose_ieml
from ieml_compose import build_ordered_ieml, build_usl_sentence


# ============================================================
# Load lexicon
# ============================================================
DEFAULT_LEXICON_FILE = "lexicon.json"
DEFAULT_REVERSE_LEXICON_FILE = "reverse_lexicon.json"
APP_DIR = Path(__file__).resolve().parent


def load_lexicon(path: Path):
    """Load lexicon JSON safely.

    Returns:
        (lexicon_dict, error_message_or_None)
    """
    try:
        data = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}, f"Lexicon not found: {path}"
    except OSError as e:
        return {}, f"Could not read lexicon: {path} ({e})"

    try:
        obj = json.loads(data)
    except json.JSONDecodeError as e:
        return {}, f"Invalid lexicon JSON: {path} ({e})"

    if not isinstance(obj, dict):
        return {}, f"Lexicon JSON must be an object/dict: {path}"

    # Normalize keys to lowercase strings.
    lex = {}
    for k, v in obj.items():
        if not isinstance(k, str):
            continue
        if not isinstance(v, str):
            continue
        lex[k.strip().lower()] = v.strip()

    # Add lightweight aliases for inline glosses like:
    #   "to make - with verb"  -> "to make"
    #   "to have competence - to act or decide" -> "to have competence"
    # This improves matching for inflected verbs that resolve to "to <lemma>".
    for key, code in list(lex.items()):
        if " - " in key:
            alias = key.split(" - ", 1)[0].strip()
            if alias and alias not in lex:
                lex[alias] = code

    # Small quality-of-life alias: treat "an" like "a" when only "a" exists.
    if "a" in lex and "an" not in lex:
        lex["an"] = lex["a"]

    if not lex:
        return {}, f"Lexicon loaded but empty: {path}"

    return lex, None


def load_reverse_lexicon(path: Path):
    """Load reverse lexicon JSON safely.

    Returns:
        (reverse_lexicon_dict, error_message_or_None)

    Expected format:
        {"IEML-CODE": ["english phrase", ...]}
    """
    try:
        data = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}, f"Reverse lexicon not found: {path}"
    except OSError as e:
        return {}, f"Could not read reverse lexicon: {path} ({e})"

    try:
        obj = json.loads(data)
    except json.JSONDecodeError as e:
        return {}, f"Invalid reverse lexicon JSON: {path} ({e})"

    if not isinstance(obj, dict):
        return {}, f"Reverse lexicon JSON must be an object/dict: {path}"

    rev = {}
    for code, phrases in obj.items():
        if not isinstance(code, str):
            continue
        if isinstance(phrases, str):
            phrases = [phrases]
        if not isinstance(phrases, list):
            continue
        clean = [p for p in phrases if isinstance(p, str) and p.strip()]
        if clean:
            rev[code.strip()] = clean

    if not rev:
        return {}, f"Reverse lexicon loaded but empty: {path}"

    return rev, None


def build_reverse_from_forward(lexicon: dict) -> dict:
    """Best-effort reverse lexicon derived from the forward lexicon.

    Forward lexicon is {english_phrase: ieml_code}; reverse becomes
    {ieml_code: [english_phrase, ...]}.
    """
    rev: dict = {}
    for phrase, code in (lexicon or {}).items():
        if not isinstance(phrase, str) or not isinstance(code, str):
            continue
        code = code.strip()
        phrase = phrase.strip().lower()
        if not code or not phrase:
            continue
        rev.setdefault(code, []).append(phrase)

    # Keep lists stable and readable.
    for code, phrases in rev.items():
        rev[code] = sorted(set(phrases))
    return rev


DEFAULT_LEXICON_PATH = APP_DIR / DEFAULT_LEXICON_FILE
LEXICON, LEXICON_ERROR = load_lexicon(DEFAULT_LEXICON_PATH)
MAX_PHRASE_LEN = max((len(k.split()) for k in LEXICON.keys()), default=1)

DEFAULT_REVERSE_LEXICON_PATH = APP_DIR / DEFAULT_REVERSE_LEXICON_FILE
REVERSE_LEXICON, REVERSE_LEXICON_ERROR = load_reverse_lexicon(DEFAULT_REVERSE_LEXICON_PATH)
if (not REVERSE_LEXICON) and LEXICON:
    # If reverse_lexicon.json isn't present, still enable reverse translation.
    REVERSE_LEXICON = build_reverse_from_forward(LEXICON)
    if REVERSE_LEXICON_ERROR:
        REVERSE_LEXICON_ERROR = f"{REVERSE_LEXICON_ERROR} (using forward-derived reverse lexicon)"


# ============================================================
# Suggestions
# ============================================================
def suggest_similar(token: str, lexicon_keys, n: int = 5):
    token = token.lower().strip()
    if not token:
        return []
    return difflib.get_close_matches(token, lexicon_keys, n=n, cutoff=0.6)


# ============================================================
# GUI
# ============================================================
class IEMLApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.lexicon = dict(LEXICON)
        self.lexicon_path = DEFAULT_LEXICON_PATH
        self.max_phrase_len = MAX_PHRASE_LEN
        self.lexicon_keys = sorted(self.lexicon.keys())

        self.reverse_lexicon = dict(REVERSE_LEXICON)
        self.reverse_lexicon_path = DEFAULT_REVERSE_LEXICON_PATH
        self.dark_mode = False
        self._updating = False

        self._debounce_after_id = None
        self._job_seq = 0
        self._executor = ThreadPoolExecutor(max_workers=1)

        self.mode_var = tk.StringVar(value="en2ieml")
        self.output_var = tk.StringVar(value="flat")

        root.title("IEML Translator — Coordination & Possession Ready")
        root.geometry("1300x750")

        # Layout
        self.main_paned = tk.PanedWindow(root, orient=tk.VERTICAL)
        self.main_paned.pack(fill="both", expand=True)

        self.top_paned = tk.PanedWindow(self.main_paned, orient=tk.HORIZONTAL)
        self.main_paned.add(self.top_paned, stretch="always")

        self.frame_en = tk.Frame(self.top_paned)
        self.top_paned.add(self.frame_en, stretch="always")

        self.frame_ieml = tk.Frame(self.top_paned)
        self.top_paned.add(self.frame_ieml, stretch="always")

        self.frame_explain = tk.Frame(self.main_paned)
        self.main_paned.add(self.frame_explain, stretch="always")

        # Bars
        self.bar_top = tk.Frame(self.frame_en)
        self.bar_top.pack(fill="x")

        self.lbl_en = tk.Label(self.bar_top, text="English Input")
        self.lbl_en.pack(side="left", padx=8)

        self.rad_en2ieml = tk.Radiobutton(
            self.bar_top,
            text="EN → IEML",
            value="en2ieml",
            variable=self.mode_var,
            command=self.on_mode_changed,
        )
        self.rad_en2ieml.pack(side="left", padx=8)

        self.rad_ieml2en = tk.Radiobutton(
            self.bar_top,
            text="IEML → EN",
            value="ieml2en",
            variable=self.mode_var,
            command=self.on_mode_changed,
        )
        self.rad_ieml2en.pack(side="left", padx=8)

        self.btn_dark = tk.Button(
            self.bar_top, text="🌙 Dark Mode", command=self.toggle_dark
        )
        self.btn_dark.pack(side="right", padx=8)

        self.bar_top_ieml = tk.Frame(self.frame_ieml)
        self.bar_top_ieml.pack(fill="x")

        self.lbl_ieml = tk.Label(self.bar_top_ieml, text="IEML Output")
        self.lbl_ieml.pack(side="left", padx=8)

        self.rad_out_flat = tk.Radiobutton(
            self.bar_top_ieml,
            text="Flat",
            value="flat",
            variable=self.output_var,
            command=self._kickoff_translation,
        )
        self.rad_out_flat.pack(side="left", padx=6)

        self.rad_out_usl = tk.Radiobutton(
            self.bar_top_ieml,
            text="USL sentence",
            value="usl",
            variable=self.output_var,
            command=self._kickoff_translation,
        )
        self.rad_out_usl.pack(side="left", padx=6)

        # Text areas
        self.txt_en = scrolledtext.ScrolledText(self.frame_en, wrap="word")
        self.txt_en.pack(fill="both", expand=True, padx=6, pady=6)

        self.txt_ieml = scrolledtext.ScrolledText(self.frame_ieml, wrap="word")
        self.txt_ieml.pack(fill="both", expand=True, padx=6, pady=6)

        self.lbl_explain = tk.Label(
            self.frame_explain, text="Explanation / Analysis"
        )
        self.lbl_explain.pack(anchor="w", padx=8)

        self.bar_status = tk.Frame(self.frame_explain)
        self.bar_status.pack(fill="x")
        self.status_var = tk.StringVar(value="Ready")
        self.lbl_status = tk.Label(self.bar_status, textvariable=self.status_var, anchor="w")
        self.lbl_status.pack(side="left", padx=8)

        self.btn_lexicon = tk.Button(
            self.bar_status, text="Load lexicon…", command=self.pick_lexicon
        )
        self.btn_lexicon.pack(side="right", padx=8)

        self.btn_reverse_lexicon = tk.Button(
            self.bar_status, text="Load reverse…", command=self.pick_reverse_lexicon
        )
        self.btn_reverse_lexicon.pack(side="right", padx=8)

        self.txt_explain = scrolledtext.ScrolledText(
            self.frame_explain, wrap="word", height=12
        )
        self.txt_explain.pack(fill="both", expand=True, padx=6, pady=6)

        self.txt_en.bind("<KeyRelease>", self.on_english_changed)
        self.txt_ieml.bind("<KeyRelease>", self.on_ieml_changed)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.apply_theme()

        self.on_mode_changed()

        if LEXICON_ERROR:
            self.status_var.set("Lexicon error")
            self.txt_explain.insert("1.0", f"{LEXICON_ERROR}\n\nClick 'Load lexicon…' to select lexicon.json")
        else:
            self.status_var.set(f"Lexicon loaded: {len(self.lexicon)} entries")

        if REVERSE_LEXICON_ERROR:
            # Keep this non-fatal; EN→IEML should still work.
            self.txt_explain.insert(
                "end",
                f"\n\nReverse lexicon error: {REVERSE_LEXICON_ERROR}\nClick 'Load reverse…' to select reverse_lexicon.json",
            )
        else:
            # Keep status informative but not noisy.
            if self.reverse_lexicon:
                self.txt_explain.insert(
                    "end",
                    f"\n\nReverse lexicon ready: {len(self.reverse_lexicon)} codes",
                )

    # ====================================================
    # Theme
    # ====================================================
    def toggle_dark(self):
        self.dark_mode = not self.dark_mode
        self.apply_theme()

    def apply_theme(self):
        bg, fg = ("#1e1e1e", "#ffffff") if self.dark_mode else ("#f0f0f0", "#000000")

        for w in [
            self.root,
            self.main_paned,
            self.top_paned,
            self.frame_en,
            self.frame_ieml,
            self.frame_explain,
            self.bar_top,
            self.bar_top_ieml,
        ]:
            try:
                w.configure(bg=bg)
            except tk.TclError:
                pass

        for txt in [self.txt_en, self.txt_ieml, self.txt_explain]:
            txt.configure(bg=bg, fg=fg, insertbackground=fg)

        for lbl in [self.lbl_en, self.lbl_ieml, self.lbl_explain]:
            lbl.configure(bg=bg, fg=fg)

        self.btn_dark.configure(
            bg=bg,
            fg=fg,
            text="☀ Light Mode" if self.dark_mode else "🌙 Dark Mode",
        )

        self.btn_lexicon.configure(bg=bg, fg=fg)
        self.btn_reverse_lexicon.configure(bg=bg, fg=fg)
        self.lbl_status.configure(bg=bg, fg=fg)

        for rb in [self.rad_en2ieml, self.rad_ieml2en]:
            rb.configure(bg=bg, fg=fg, selectcolor=bg, activebackground=bg, activeforeground=fg)

        for rb in [self.rad_out_flat, self.rad_out_usl]:
            rb.configure(bg=bg, fg=fg, selectcolor=bg, activebackground=bg, activeforeground=fg)

    # ====================================================
    # Input handling
    # ====================================================
    def on_english_changed(self, event=None):
        if self._updating:
            return
        if self.mode_var.get() != "en2ieml":
            return

        if self._debounce_after_id is not None:
            try:
                self.root.after_cancel(self._debounce_after_id)
            except Exception:
                pass
            self._debounce_after_id = None

        # Debounce: only run after typing pauses.
        self._debounce_after_id = self.root.after(250, self._kickoff_translation)

    def on_ieml_changed(self, event=None):
        if self._updating:
            return
        if self.mode_var.get() != "ieml2en":
            return

        if self._debounce_after_id is not None:
            try:
                self.root.after_cancel(self._debounce_after_id)
            except Exception:
                pass
            self._debounce_after_id = None

        self._debounce_after_id = self.root.after(250, self._kickoff_translation)

    def on_mode_changed(self):
        mode = self.mode_var.get()

        # Cancel pending debounce
        if self._debounce_after_id is not None:
            try:
                self.root.after_cancel(self._debounce_after_id)
            except Exception:
                pass
            self._debounce_after_id = None

        self._updating = True
        try:
            if mode == "en2ieml":
                self.lbl_en.configure(text="English Input")
                self.lbl_ieml.configure(text="IEML Output")
                self.txt_en.configure(state="normal")
                self.txt_ieml.configure(state="disabled")
            else:
                self.lbl_en.configure(text="English Output")
                self.lbl_ieml.configure(text="IEML Input")
                self.txt_en.configure(state="disabled")
                self.txt_ieml.configure(state="normal")
        finally:
            self._updating = False

        self._kickoff_translation()

    def _kickoff_translation(self):
        self._debounce_after_id = None

        mode = self.mode_var.get()
        if mode == "en2ieml":
            text = self.txt_en.get("1.0", tk.END).strip()
        else:
            text = self.txt_ieml.get("1.0", tk.END).strip()

        if not text:
            self._clear_output()
            self.status_var.set("Ready")
            return

        if len(text) > 5000:
            self._updating = True
            self.txt_ieml.delete("1.0", tk.END)
            self.txt_ieml.insert("1.0", "[INPUT TOO LONG]")
            self.txt_explain.delete("1.0", tk.END)
            self.txt_explain.insert(
                "1.0",
                "Input is too long for real-time parsing. Please shorten it (max 5000 characters).",
            )
            self._updating = False
            self.status_var.set("Input too long")
            return

        self._job_seq += 1
        job_id = self._job_seq
        self.status_var.set("Translating…")

        if mode == "en2ieml":
            future = self._executor.submit(self.run_pipeline_en2ieml, text)
        else:
            future = self._executor.submit(self.run_pipeline_ieml2en, text)

        def _done_callback(f):
            try:
                structured, explanation = f.result()
            except Exception as e:
                structured = "[ERROR]"
                explanation = f"Pipeline error: {e!r}"

            def _apply_if_current():
                if job_id != self._job_seq:
                    return
                self._updating = True

                if self.mode_var.get() == "en2ieml":
                    self.txt_ieml.configure(state="normal")
                    self.txt_ieml.delete("1.0", tk.END)
                    self.txt_ieml.insert("1.0", structured)
                    self.txt_ieml.configure(state="disabled")
                else:
                    self.txt_en.configure(state="normal")
                    self.txt_en.delete("1.0", tk.END)
                    self.txt_en.insert("1.0", structured)
                    self.txt_en.configure(state="disabled")

                self.txt_explain.delete("1.0", tk.END)
                self.txt_explain.insert("1.0", explanation)
                self._updating = False
                self.status_var.set("Ready")

            self.root.after(0, _apply_if_current)

        future.add_done_callback(_done_callback)

    def _clear_output(self):
        self._updating = True

        self.txt_ieml.configure(state="normal")
        self.txt_ieml.delete("1.0", tk.END)
        self.txt_ieml.configure(state="disabled")

        self.txt_en.configure(state="normal")
        self.txt_en.delete("1.0", tk.END)
        if self.mode_var.get() == "en2ieml":
            self.txt_en.configure(state="normal")
        else:
            self.txt_en.configure(state="disabled")

        self.txt_explain.delete("1.0", tk.END)
        self._updating = False

    def pick_lexicon(self):
        path = filedialog.askopenfilename(
            title="Select lexicon.json",
            filetypes=[("JSON", "*.json"), ("All files", "*")],
            initialdir=str(APP_DIR),
        )
        if not path:
            return
        lex, err = load_lexicon(Path(path))
        if err:
            self.status_var.set("Lexicon error")
            self._updating = True
            self.txt_explain.delete("1.0", tk.END)
            self.txt_explain.insert("1.0", err)
            self._updating = False
            return

        self.lexicon_path = Path(path)
        self.lexicon = lex
        self.max_phrase_len = max((len(k.split()) for k in self.lexicon.keys()), default=1)
        self.lexicon_keys = sorted(self.lexicon.keys())

        # If no explicit reverse lexicon is loaded, rebuild from forward.
        if not self.reverse_lexicon:
            self.reverse_lexicon = build_reverse_from_forward(self.lexicon)

        self.status_var.set(f"Lexicon loaded: {len(self.lexicon)} entries")
        self._kickoff_translation()

    def pick_reverse_lexicon(self):
        path = filedialog.askopenfilename(
            title="Select reverse_lexicon.json",
            filetypes=[("JSON", "*.json"), ("All files", "*")],
            initialdir=str(APP_DIR),
        )
        if not path:
            return
        rev, err = load_reverse_lexicon(Path(path))
        if err:
            self.status_var.set("Reverse lexicon error")
            self._updating = True
            self.txt_explain.delete("1.0", tk.END)
            self.txt_explain.insert("1.0", err)
            self._updating = False
            return

        self.reverse_lexicon_path = Path(path)
        self.reverse_lexicon = rev
        self.status_var.set(f"Reverse lexicon loaded: {len(self.reverse_lexicon)} codes")
        self._kickoff_translation()

    def on_close(self):
        try:
            self._executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        self.root.destroy()

    # ====================================================
    # Pipeline
    # ====================================================
    def run_pipeline_en2ieml(self, text: str):
        clauses = split_clauses(text)

        explanation = []
        structured_out = []

        explanation.append(f"Detected {len(clauses)} clause(s):")
        for i, c in enumerate(clauses, 1):
            explanation.append(f"  {i}. {c}")
        explanation.append("")

        for idx, clause in enumerate(clauses, 1):
            explanation.append(f"--- Clause {idx} ---")
            explanation.append(f"Text: {clause}")

            tokens, tagged = analyze_sentence(clause)
            roles = detect_roles(tagged, self.lexicon)

            explanation.append("Roles:")
            explanation.append(f"  subject: {roles.get('subject')}")
            explanation.append(f"  verb   : {roles.get('verb')}")
            explanation.append(f"  object : {roles.get('object')}")
            explanation.append(f"  time   : {roles.get('time')}")
            explanation.append(f"  place  : {roles.get('place')}")
            explanation.append(f"  prep   : {roles.get('preposition')} {roles.get('prep_object')}")
            explanation.append("")

            norm = normalize_text(clause)
            gm_tokens = greedy_match(norm, self.lexicon, self.max_phrase_len)
            explanation.append(f"Greedy tokens: {gm_tokens}")

            unknowns = []
            for t in gm_tokens:
                # Unknown tokens show up in fallback, but we compute here for suggestions.
                # If lexicon is empty, everything is unknown.
                from greedy_matcher import lookup_word
                if lookup_word(t, self.lexicon) is None:
                    unknowns.append(t)

            if unknowns:
                uniq_unknowns = sorted(set(unknowns))
                explanation.append("Unknown tokens:")

                enable_suggestions = os.environ.get("COACH_ENABLE_SUGGESTIONS", "1") == "1"
                max_unknowns = int(os.environ.get("COACH_MAX_UNKNOWN_TOKENS", "20"))

                if len(uniq_unknowns) > max_unknowns:
                    explanation.append(
                        f"  ({len(uniq_unknowns)} unknown items; showing first {max_unknowns})"
                    )
                    uniq_unknowns = uniq_unknowns[:max_unknowns]

                # difflib.get_close_matches can be slow on very large lexicons.
                allow_slow = os.environ.get("COACH_ALLOW_SLOW_SUGGESTIONS", "0") == "1"
                lexicon_too_big = len(self.lexicon_keys) > 50000

                for ut in uniq_unknowns:
                    if enable_suggestions and (allow_slow or not lexicon_too_big):
                        sugg = suggest_similar(ut, self.lexicon_keys, n=5)
                        if sugg:
                            explanation.append(f"  - {ut}: {', '.join(sugg)}")
                        else:
                            explanation.append(f"  - {ut}: (no close matches)")
                    else:
                        explanation.append(f"  - {ut}")

                if enable_suggestions and lexicon_too_big and not allow_slow:
                    explanation.append(
                        "(Suggestions disabled for speed; set COACH_ALLOW_SLOW_SUGGESTIONS=1 to enable.)"
                    )

            # === THIS IS THE KEY FIX ===
            # build_ordered_ieml now receives roles that may contain LISTS
            if self.output_var.get() == "usl":
                structured_ieml, details = build_usl_sentence(roles, self.lexicon)
            else:
                structured_ieml, details = build_ordered_ieml(roles, self.lexicon)

            structured_out.append(structured_ieml or "[NO-IEML]")

            explanation.append("Semantic IEML:")
            explanation.append(structured_ieml or "[NO-IEML]")
            explanation.append("Semantic details:")

            for r, tok, code in details:
                tok_str = " ".join(tok) if isinstance(tok, list) else str(tok)
                explanation.append(f"  {r:10s} → {tok_str:25s} → {code}")

            codes, fallback = compose_ieml(gm_tokens, self.lexicon)
            explanation.append("Fallback IEML:")
            explanation.append(fallback)

            explanation.append("")

        combined = " * ".join(structured_out)
        explanation.append("=== Combined structured IEML ===")
        explanation.append(combined)

        return combined, "\n".join(explanation)

    def run_pipeline_ieml2en(self, ieml_text: str):
        explanation = []
        if not self.reverse_lexicon:
            return "[NO REVERSE LEXICON]", "Reverse lexicon not loaded. Click 'Load reverse…'."

        raw = ieml_text.strip()
        if not raw:
            return "", "(empty input)"

        # Split on '*' and whitespace; keep only non-empty tokens.
        toks = [t for t in re.split(r"[\s\*]+", raw) if t]

        out_parts = []
        missing = []

        for t in toks:
            if t in self.reverse_lexicon:
                phrases = self.reverse_lexicon[t]
                out_parts.append(phrases[0])
                explanation.append(f"{t} → {', '.join(phrases[:6])}{' …' if len(phrases) > 6 else ''}")
            else:
                out_parts.append(f"[UNKNOWN:{t}]")
                missing.append(t)
                explanation.append(f"{t} → [UNKNOWN]")

        if missing:
            explanation.append("")
            explanation.append(f"Unknown codes: {', '.join(missing)}")

        english = " ".join(out_parts)
        return english, "\n".join(explanation)


# ============================================================
# Entry point
# ============================================================
if __name__ == "__main__":
    root = tk.Tk()
    app = IEMLApp(root)
    root.mainloop()
