"""Extracts the model's final answer from its response text and scores it
against the official answer key, per the question's `answer_format`.

Scoring rule (carried forward from csir_net_eval, now generalized across
answer_format instead of hardcoded to option numbers): a response with no
parseable "Final Answer:" line is scored as *unattempted* (0, no penalty),
distinct from a parsed-but-wrong answer (penalized at the question's own
`negative_marks`) -- mirroring how the real exam scores a blank response.

Four answer_format values, four comparators:
    SingleLetter / MultiLetter -- exact-set match over labeled choices
        (works whether a paper labels choices A/B/C... like TMUA/STEP, or
        1/2/3... like CSIR-NET; both are just tokens to this comparator)
    Number     -- numeric comparison with a relative tolerance, so "3.5"
                  and "7/2" and "3.50" all match; falls back to the
                  Expression comparator when either side isn't a plain
                  number (a LaTeX \\frac{2}{19} vs a plain 2/19)
    Expression -- best-effort SymPy equivalence (falls back to whitespace-
                  and-case-insensitive string equality if SymPy can't parse
                  either side, e.g. prose or an un-parseable LaTeX form)

Extraction robustness (added after the first full eval run, where ~288
MultiLetter cells were misgraded as `incorrect` despite being right):
models write the same answer set many different ways, and the answer key
itself is written compactly. Three real artifact classes are normalized
away for the letter/number-choice formats:
  1. Separator style -- key "ACD" vs response "A,C,D" vs "B, C, D". A
     compact run of option letters is exploded into individual labels, so
     all three normalize to the same set. Digit runs are NOT exploded
     (option "10" must not become "1","0"), which is safe because numeric
     option keys are always comma-separated in these exams.
  2. Prose lead-ins -- "Final Answer: seems to be 2, 3", "should be A",
     "is E". Whole-word stopwords are stripped before tokenizing. The
     stopword list deliberately contains no single letter A-H, and it must
     contain "be"/"and"/"all" specifically: those are pure A-H letter runs
     that would otherwise explode into bogus option labels (be -> B,E).
  3. Markdown/LaTeX noise -- "506**", "\\boxed{...}", "$...$", backticks,
     stray quotes.
These are applied ONLY to SingleLetter/MultiLetter (and the markdown strip
to Number). Applying set-of-tokens logic to Expression would be actively
wrong -- \\frac{(p^n-1)(p^n-p)}{...} and \\frac{(p^n-1)(p^{n-1}-1)}{...}
are different expressions that happen to share a token multiset.
"""

from __future__ import annotations

import os
import re

_FINAL_ANSWER_RE = re.compile(r"final\s*answer\s*:?\s*(.+)", re.IGNORECASE)

# Highest option label in use across these exams (TMUA goes up to H).
_MAX_OPTION_LETTER = "H"

# "none of the listed options is correct" -- a real answer, distinct from
# both a wrong option and an unattempted question. The prompt asks for
# "N/A"; keys in the corpus already use it (ita_2025_fase1_0009), and
# Portuguese papers may phrase it natively.
#
# This MUST be checked before tokenizing: "N/A" otherwise decomposes to
# tokens N (dropped, outside A-H) and A (kept), i.e. it silently becomes
# option A, so a model answering "A" would score correct against an N/A
# key -- and vice versa.
_NO_CORRECT_OPTION_RE = re.compile(
    r"^(n\.?\s*/?\s*a\.?|none(\s+of\s+the\s+(above|options|choices))?"
    r"|nenhuma?(\s+das\s+(alternativas|op[cç][oõ]es))?)$",
    re.IGNORECASE,
)
_NO_CORRECT_OPTION = ("<NO_CORRECT_OPTION>",)

# Whole words stripped before tokenizing a letter/number-choice answer.
# INVARIANT: never add a single letter A-H here, and keep any pure A-H
# letter run (be, ad, ace, ...) in the list -- those explode into bogus
# option labels otherwise. See class (2) in the module docstring.
_ANSWER_STOPWORDS = {
    # NOTE: "a"/"an" are deliberately absent -- "A" is a real option label.
    "seems", "to", "be", "should", "is", "are", "was", "were", "the",
    "answer", "answers", "option", "options", "choice", "choices",
    "correct", "incorrect", "true", "false", "valid", "likely", "probably",
    "appears", "therefore", "thus", "hence", "so", "we", "have", "get",
    "obtain", "final", "and", "or", "both", "all", "none", "only", "of",
    "it", "that", "this", "statement", "statements", "given", "above",
}


def extract_raw_answer(response_text: "str | None") -> "str | None":
    """Returns the raw text after the LAST "Final Answer:" occurrence
    (tolerates the model echoing the instructions earlier in its own
    reasoning), stripped and with a trailing period dropped, or None if no
    match at all."""
    if not response_text:
        return None
    matches = _FINAL_ANSWER_RE.findall(response_text)
    if not matches:
        return None
    raw = matches[-1].strip()
    # take only the first line -- a model that keeps writing after the
    # answer (extra commentary) shouldn't pull that into the extracted value
    raw = raw.splitlines()[0].strip()
    return raw.rstrip(".").strip() or None


def _strip_wrappers(s: str) -> str:
    """Packaging that is always safe to remove, in any context: \\boxed{},
    $...$, backticks, \\text{}, surrounding quotes, trailing punctuation."""
    s = s or ""
    for _ in range(3):  # \boxed{\frac{..}{..}} can nest
        s = re.sub(r"\\boxed\s*\{(.*)\}", r"\1", s, flags=re.DOTALL)
    s = s.replace("$", "").replace("`", "")
    s = re.sub(r"\\text\s*\{([^}]*)\}", r"\1", s)
    return s.strip().strip("\"'").strip().rstrip(".:").strip()


def strip_markup(s: str) -> str:
    """_strip_wrappers plus markdown bold. Only for the option-label and
    plain-number paths -- NOT for math, where "**" is exponentiation and
    stripping it would silently turn x**2+1 into the symbol x2+1."""
    return _strip_wrappers(_strip_wrappers(s or "").replace("**", ""))


def _normalize_tokens(s: str) -> "tuple[str, ...]":
    """For SingleLetter/MultiLetter: reduce an answer to an unordered set of
    option labels, tolerating separator style, prose lead-ins, and markdown
    (see the module docstring's three artifact classes).

    A paper labels its choices ONE way -- letters or numbers, never both --
    so treating letter and digit tokens as interchangeable here is
    unambiguous in practice."""
    s = strip_markup(s)
    # before any tokenizing: "N/A" must not decompose into option A
    if _NO_CORRECT_OPTION_RE.match(s.strip()):
        return _NO_CORRECT_OPTION
    # drop prose words first, so a pure A-H word like "be" never reaches the
    # exploder below and turns into option labels B and E
    words = re.split(r"([A-Za-z]+|\d+)", s)
    kept = [w for w in words if not (w.isalpha() and w.lower() in _ANSWER_STOPWORDS)]
    s = "".join(kept)

    out: "list[str]" = []
    for tok in re.findall(r"[A-Za-z]+|\d+", s):
        if tok.isdigit():
            out.append(tok)  # never split: option "10" must stay "10"
        elif len(tok) == 1 and "A" <= tok.upper() <= _MAX_OPTION_LETTER:
            out.append(tok.upper())
        elif tok.isalpha() and all("A" <= c.upper() <= _MAX_OPTION_LETTER for c in tok):
            out.extend(c.upper() for c in tok)  # compact run: "ACD" -> A, C, D
        # anything else is leftover prose ("Formulation") -- drop it
    return tuple(sorted(set(out)))


def _latex_to_expr(s: str) -> str:
    """Rewrite the small LaTeX subset that shows up in these answer keys
    into something sympy's parser accepts. Not a general LaTeX parser --
    just \\frac, \\sqrt, spacing macros, and \\cdot, which is what actually
    appears (e.g. key '\\frac{2}{19}' vs response '2/19')."""
    s = _strip_wrappers(s)  # NOT strip_markup: "**" is exponentiation here
    s = re.sub(r"\\left|\\right|\\,|\\;|\\!|\\ ", "", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi")
    # \sqrt and \frac must be resolved innermost-first and interleaved: the
    # brace-matching below is non-recursive ([^{}]*), so \frac{5\sqrt{2}}{2}
    # only becomes matchable once its inner \sqrt{2} has collapsed.
    for _ in range(6):
        before = s
        s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", s)
        s = re.sub(r"\\sqrt\s*(\w)", r"sqrt(\1)", s)
        s = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", s)
        if s == before:
            break
    s = s.replace("^", "**").replace("{", "(").replace("}", ")")
    return s.strip()


def _parse_number(s: str) -> "float | None":
    s = strip_markup(s or "").replace(",", "").replace(" ", "")
    if not s:
        return None
    m = re.fullmatch(r"[-+]?\d+(?:\.\d+)?/\d+(?:\.\d+)?", s)
    if m:
        try:
            num, den = s.split("/")
            return float(num) / float(den)
        except (ValueError, ZeroDivisionError):
            return None
    try:
        return float(s)
    except ValueError:
        return None


def _eval_number(s: str) -> "float | None":
    """`_parse_number`, falling back to evaluating a closed-form expression.

    A Number-format key is a decimal, but a MathTypes derivation ends on
    whatever SymPy produced, which is usually exact and symbolic -- `4 -
    sqrt(10)` for a key of `0.83 OR 0.84`, `3*pi/4` for `2.35 TO 2.37`. Those
    are right answers, and `_parse_number` returns None for both, so the band
    and alternation comparators below could never accept them: the question
    was unwinnable for any method that answers exactly rather than rounding.

    Only closed-form REAL numbers come back. A symbol (`AC`), a tuple (`2,4`),
    a relation (`x < 6561`) and a complex value all return None and fall
    through to the comparator that actually understands them.
    """
    v = _parse_number(s)
    if v is not None:
        return v
    text = (s or "").strip()
    if not text:
        return None
    try:
        from sympy.parsing.sympy_parser import (
            implicit_multiplication_application, parse_expr, standard_transformations,
        )
        tf = standard_transformations + (implicit_multiplication_application,)
        expr = parse_expr(_latex_to_expr(text), transformations=tf, evaluate=True)
        if not getattr(expr, "is_number", False):
            return None
        val = complex(expr.evalf())
        if abs(val.imag) > 1e-12:
            return None
        return float(val.real)
    except Exception:
        return None


# A key written "0.78" states its own precision: the examiner rounded to two
# decimals, so anything that rounds to 0.78 is the value they meant. The
# default 1e-4 relative tolerance is far tighter than that and rejected exact
# answers for being exact -- 102315/131072 = 0.780605 scored wrong against a
# key of 0.78 for four separate models.
#
# Only a key carrying an explicit decimal point gets this widening. An integer
# key ("31") is an exact count, not a rounded measurement, and must keep
# scoring 30.6 wrong.
def _key_half_ulp(correct: str) -> "float | None":
    m = re.fullmatch(r"\s*[-+]?\d+\.(\d+)\s*", strip_markup(correct or ""))
    return 0.5 * 10 ** -len(m.group(1)) if m else None


def _numbers_match(extracted: str, correct: str, rel_tol: float = 1e-4, abs_tol: float = 1e-6) -> bool:
    a, b = _eval_number(extracted), _eval_number(correct)
    if a is None or b is None:
        # not both plain numbers -- a Number-format key is often written in
        # LaTeX ("\frac{5\sqrt{2}}{2}") while the model answers in plain
        # notation ("5\sqrt{2}/2"). Defer to the symbolic comparator rather
        # than a string compare that would call those two different.
        return _expressions_match(extracted, correct)
    tol = max(abs_tol, rel_tol * max(abs(a), abs(b)), _key_half_ulp(correct) or 0.0)
    return abs(a - b) <= tol


def _normalize_str(s: str) -> str:
    return re.sub(r"\s+", "", s or "").lower()


# JEE Advanced numeric keys are sometimes published as a tolerance band rather
# than a single value ("2.35 TO 2.37"), because the official key allows for
# rounding at the second decimal place. A few are published as two discrete
# acceptable values instead ("0.83 OR 0.84"). Both forms live in
# correct_answer, so they have to be understood here or the question is
# unwinnable for every method.
#
# The two forms mean different things and are handled differently:
#   "X TO Y"  -> inclusive interval; anything in [X, Y] is correct
#   "X OR Y"  -> two discrete alternatives; each is compared on its own terms
# Treating OR as an interval would wrongly accept 0.835 for "0.83 OR 0.84".
_RANGE_RE = re.compile(
    r"^\s*([-+]?\d+(?:\.\d+)?)\s*(?:to|--|—|–)\s*([-+]?\d+(?:\.\d+)?)\s*$", re.IGNORECASE)
_ALTERNATIVES_RE = re.compile(r"\s+(?:or|OR)\s+")


def _parse_range(correct: str) -> "tuple[float, float] | None":
    """Parse an inclusive numeric band, or None if the key isn't one.

    Deliberately strict: both endpoints must be plain numbers and the whole
    string must be consumed, so a prose answer containing the word "to"
    ("from 1 to 5 apples") is not silently reinterpreted as a band. A bare
    hyphen is NOT accepted as a separator -- "-2-3" is too easy to read as
    an expression rather than a range."""
    m = _RANGE_RE.match(strip_markup(correct or ""))
    if not m:
        return None
    try:
        lo, hi = float(m.group(1)), float(m.group(2))
    except ValueError:
        return None
    return (lo, hi) if lo <= hi else (hi, lo)


def _in_range(extracted: str, bounds: "tuple[float, float]",
              abs_tol: float = 1e-9) -> bool:
    """Inclusive membership. abs_tol only absorbs float-repr error at the
    endpoints (2.37 parsing to 2.3700000000000006), not real slack."""
    value = _eval_number(extracted)
    if value is None:
        return False
    lo, hi = bounds
    return (lo - abs_tol) <= value <= (hi + abs_tol)


def _split_alternatives(correct: str) -> "list[str]":
    """Split "0.83 OR 0.84" into its acceptable values. Returns a single-item
    list when there is no alternation, so callers can treat every key
    uniformly.

    Every part must parse as a plain number, otherwise the key is left whole.
    Without that guard a prose key like "Rotation or reflection" would split
    into two alternatives and then accept "Rotation" alone as correct --
    turning a stricter key into a looser one. Every alternation key in the
    corpus is numeric (8 rows, all jee_advanced), so requiring numbers costs
    nothing and closes that hole."""
    parts = [p.strip() for p in _ALTERNATIVES_RE.split(correct or "") if p.strip()]
    if len(parts) < 2 or any(_parse_number(p) is None for p in parts):
        return [correct]
    return parts


def _expressions_match(extracted: str, correct: str) -> bool:
    r"""Expression equivalence -- delegated to expr_match.

    This used to be the single `sympy.simplify(e1 - e2) == 0` check inlined
    below, which was written when JEE and TMUA were the only corpora here and
    neither has a single Expression-keyed question. CMI, IME and ITA are mostly
    Expression, and on them it scored correct answers wrong at scale: multi-
    value keys (`b=6+\sqrt{11}, c=6-\sqrt{11}`), Portuguese alternation
    (`\text{ou}`), unicode math (`2π`), `\pm`, matrices and trailing units
    all parse to nothing comparable. See expr_match's module docstring for the
    five failure classes and exam_eval/test_expr_match.py for the stub problems
    that pin them -- including the ones that must keep scoring WRONG.
    """
    from . import expr_match
    return expr_match.expressions_match(extracted, correct)


def _expressions_match_legacy(extracted: str, correct: str) -> bool:
    """The pre-expr_match comparator, kept for A/B regrading only."""
    if _normalize_str(_strip_wrappers(extracted)) == _normalize_str(_strip_wrappers(correct)):
        return True
    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            implicit_multiplication_application, parse_expr, standard_transformations,
        )

        # implicit multiplication is required: collapsing \frac{5\sqrt{2}}{2}
        # yields "((5sqrt(2))/(2))", which the default parser rejects.
        tf = standard_transformations + (implicit_multiplication_application,)
        e1 = parse_expr(_latex_to_expr(extracted), transformations=tf, evaluate=True)
        e2 = parse_expr(_latex_to_expr(correct), transformations=tf, evaluate=True)
        return bool(sympy.simplify(e1 - e2) == 0)
    except Exception:
        return _normalize_str(extracted) == _normalize_str(correct)


def _matches_one(extracted: str, correct: str, fmt: str) -> bool:
    """The per-format comparison, against a single candidate key. Split out of
    score_response so an alternation key ("0.83 OR 0.84") can run the same
    comparison once per alternative instead of duplicating the dispatch."""
    if fmt in ("SingleLetter", "MultiLetter"):
        return _normalize_tokens(extracted) == _normalize_tokens(correct)
    if fmt == "Number":
        return _numbers_match(extracted, correct)
    if fmt == "Expression":
        return _expressions_match(extracted, correct)
    return _normalize_str(extracted) == _normalize_str(correct)


def score_response(response_text: str, correct_answer: str, answer_format: str,
                    marks: float, negative_marks: float) -> dict:
    """Returns {status, extracted_answer, is_correct, score}.
    status is one of: "correct", "incorrect", "no_answer"."""
    extracted = extract_raw_answer(response_text)
    if extracted is None:
        return {"status": "no_answer", "extracted_answer": None, "is_correct": False, "score": 0.0}

    fmt = (answer_format or "").strip()

    # Band and alternation keys are a property of the ANSWER KEY, not of the
    # answer_format column -- "2.35 TO 2.37" appears on jee_advanced rows whose
    # answer_format is empty -- so they are resolved before the format
    # dispatch. Both checks are no-ops for an ordinary single-value key.
    bounds = _parse_range(correct_answer)
    if bounds is not None:
        is_correct = _in_range(extracted, bounds)
    else:
        alternatives = _split_alternatives(correct_answer)
        is_correct = any(
            _matches_one(extracted, alt, fmt) for alt in alternatives)

    score = marks if is_correct else -negative_marks
    return {
        "status": "correct" if is_correct else "incorrect",
        "extracted_answer": extracted,
        "is_correct": is_correct,
        "score": score,
    }


# ═══════════════════════════════════════════════════════════════════
# ANSWER-FORMAT RESOLUTION — one rule, every method
# ═══════════════════════════════════════════════════════════════════
#
# THE PROBLEM THIS EXISTS TO CLOSE.
# The 35 jee_advanced rows in the manifest carry an EMPTY `answer_format`, and
# the three evaluation paths disagreed about what to do with that:
#
#   - direct inference (exam_eval/run_hardset.py) and the four prompting
#     baselines (baselines/runner.py) passed the empty string straight to
#     score_response, which falls through to `_normalize_str` equality -- so a
#     JEE Numerical answer was graded by exact string match;
#   - the MathTypes runner (eval/jee-adv-evals/hardset_mathtypes_runner.py)
#     backfilled the format from `question_type`, so the same rows were graded
#     with `_numbers_match` at rel_tol 1e-4.
#
# That is not a small difference. Re-scoring the stored direct responses under
# the lenient rule moved the JEE row by +47.1 / +39.4 / +21.8 pp for the three
# models it was measured on. MathTypes was on the lenient side and every
# baseline on the strict side, so the reported formalization tax on JEE was
# inflated by an artefact of which file did the grading.
#
# WHICH RULE IS RIGHT.
# `exam-native`, the default. JEE Advanced marks a Numerical answer on its
# value to the second decimal, not on the exact characters of the key, and the
# nine MCQ rows need token normalisation ("ABD" vs "A, B, D") that string
# equality does not do either. Exact-string on these rows is not a stricter
# reading of the exam, it is a different and wrong one, and it penalises every
# method arbitrarily rather than neutrally.
#
# Choosing the lenient rule RAISES the baselines much more than it raises
# MathTypes, which is the conservative direction for a claim about MathTypes:
# it is the rule that makes our own result look worse.
#
# `strict-string` is kept so the appendix can report the other reading. It is
# a reporting variant, not a fallback -- a paper reports one rule in the body.
#
# SUPERSEDED FOR THE BASELINES (2026-09-23): the result tables grade every
# baseline with score_response_strict below, where formatting is a strict
# requirement as it is on the real exam. The policy here still decides what the
# runners stamp into new cells, but compute_intervals re-grades those anyway.
#
# HOW TO USE IT.
# Every grading path resolves the format through `resolve_answer_format` before
# calling `score_response`. Nothing else backfills. Changing the policy is one
# call to `set_format_policy` (or the env var), then an offline re-score of
# every tree -- no API spend, since the model output is already on disk.

QTYPE_TO_FORMAT = {
    "MCQ-Single": "SingleLetter",
    "Matching": "SingleLetter",
    "MCQ-Multiple": "MultiLetter",
    "Numerical": "Number",
    "Expression": "Expression",
}

FORMAT_POLICIES = ("exam-native", "strict-string")
_FORMAT_POLICY = os.environ.get("MATHTYPES_FORMAT_POLICY", "exam-native")
if _FORMAT_POLICY not in FORMAT_POLICIES:
    raise RuntimeError(
        f"MATHTYPES_FORMAT_POLICY={_FORMAT_POLICY!r} is not one of {FORMAT_POLICIES}")


def set_format_policy(policy: str) -> None:
    """Set the rule for rows whose manifest `answer_format` is empty.

    Process-global on purpose: a run in which two rows were graded under two
    policies is exactly the failure this module exists to prevent, so the
    policy is not a per-call argument.
    """
    global _FORMAT_POLICY
    if policy not in FORMAT_POLICIES:
        raise ValueError(f"unknown format policy {policy!r}; known: {FORMAT_POLICIES}")
    _FORMAT_POLICY = policy


def format_policy() -> str:
    return _FORMAT_POLICY


# ═══════════════════════════════════════════════════════════════════
# STRICT FORMAT GRADING — the baselines' rule
# ═══════════════════════════════════════════════════════════════════
#
# An answer counts only if it is written the way the exam and the prompt
# require. A right value in the wrong form is wrong, as it would be on the real
# answer sheet. compute_intervals.py grades every baseline (CoT, PoT, PS,
# PedCoT, SelfCheck) with this, on every exam. MathTypes is not graded here.
#
#   empty format (JEE)   exact string, whitespace- and case-insensitive: the
#                        `strict-string` policy, which is what the stored JEE
#                        verdicts were graded under
#   band key ("X TO Y")  a plain decimal inside the band; no closed forms
#   letter formats       bare option labels, comma-separated ("A,C", "1,3"),
#                        or N/A -- the form the prompt asks for. "(A), (C)",
#                        "A and C", "**A**", "\boxed{A}" are wrong
#   Number               a plain decimal or integer fraction ("3.5", "7/2"),
#                        compared at rel 1e-4 -- no closed forms, no widening
#                        to the key's printed precision
#   Expression           NOT strict: the same expr_match equivalence as the
#                        default path. Exact-string on free-form expressions
#                        scores almost everything wrong and measures nothing.
#
# A key that does not itself fit its row's format (an IME "Number" row keyed
# "\sqrt{2}", an ITA "SingleLetter" row keyed with a set) would make the row
# unwinnable; those rows are graded as Expression. strict_format_of() says
# which rule a row gets, so callers can count them.

_STRICT_LABELS_RE = re.compile(r"[A-Za-z0-9]+(?:,[A-Za-z0-9]+)*")
_STRICT_NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+|\d+/\d+)")


def _is_label_key(correct: str) -> bool:
    s = re.sub(r"\s+", "", correct or "")
    return bool(_NO_CORRECT_OPTION_RE.match(s) or _STRICT_LABELS_RE.fullmatch(s))


def strict_format_of(correct_answer: str, answer_format: str) -> str:
    """The rule a row is graded under by score_response_strict."""
    fmt = (answer_format or "").strip()
    if _parse_range(correct_answer) is not None:
        return "Band"
    if fmt in ("SingleLetter", "MultiLetter") and not _is_label_key(correct_answer):
        return "Expression"
    if fmt == "Number" and not all(_parse_number(a) is not None
                                   for a in _split_alternatives(correct_answer)):
        return "Expression"
    return fmt


def _strict_one(ans: str, correct: str, rule: str) -> bool:
    if rule in ("SingleLetter", "MultiLetter"):
        if _NO_CORRECT_OPTION_RE.match(ans):
            return _normalize_tokens(correct) == _NO_CORRECT_OPTION
        if not _STRICT_LABELS_RE.fullmatch(ans):
            return False
        if rule == "SingleLetter" and "," in ans:
            return False
        return _normalize_tokens(ans) == _normalize_tokens(correct)
    if rule == "Number":
        if not _STRICT_NUMBER_RE.fullmatch(ans):
            return False
        a, b = _parse_number(ans), _parse_number(correct)
        return a is not None and b is not None and abs(a - b) <= max(1e-6, 1e-4 * max(abs(a), abs(b)))
    if rule == "Expression":
        return _expressions_match(ans, correct)
    return _normalize_str(ans) == _normalize_str(correct)


def score_response_strict(response_text: str, correct_answer: str,
                          answer_format: str) -> dict:
    """score_response under strict format grading. Same return shape."""
    extracted = extract_raw_answer(response_text)
    if extracted is None:
        return {"status": "no_answer", "extracted_answer": None, "is_correct": False, "score": 0.0}
    rule = strict_format_of(correct_answer, answer_format)
    ans = extracted if rule == "Expression" else re.sub(r"\s+", "", extracted)
    if rule == "Band":
        v = _parse_number(ans) if _STRICT_NUMBER_RE.fullmatch(ans) else None
        lo, hi = _parse_range(correct_answer)
        ok = v is not None and lo - 1e-9 <= v <= hi + 1e-9
    else:
        ok = any(_strict_one(ans, alt, rule) for alt in _split_alternatives(correct_answer))
    return {"status": "correct" if ok else "incorrect", "extracted_answer": extracted,
            "is_correct": ok, "score": 1.0 if ok else 0.0}


def resolve_answer_format(answer_format: str, question_type: str = "") -> str:
    """The format to grade this row under. Call this, never the raw column.

    A row that states its own format is graded that way under either policy --
    the policy only decides what an EMPTY format means.
    """
    fmt = (answer_format or "").strip()
    if fmt:
        return fmt
    if _FORMAT_POLICY == "strict-string":
        return ""
    return QTYPE_TO_FORMAT.get((question_type or "").strip(), "")
