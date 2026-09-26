"""Stub problems for Expression answer scoring.

Every MUST_MATCH case below is a real (key, claim) pair taken from the stored
IME/ITA/CMI hard-subset runs that the old comparator scored `incorrect` while
the model was right. Every MUST_NOT_MATCH case is either a real model error
from the same runs that must keep scoring wrong, or a near-miss constructed to
pin down a normalization that would otherwise over-accept.

The second list is the one that matters. Every fix in expr_match.py loosens the
comparison, and a comparator that accepts everything would show a beautiful
Expression accuracy and measure nothing. So each loosening is paired here with
the tightest thing it must still reject:

    \\pm expansion          must not make `1` match `\\pm 1`
    set semantics          must not let a 1-of-2 answer match a 2-value key
    unit stripping         must not eat a variable named `m`
    assignment stripping   must not eat a real equation's left-hand side
    comma splitting        must not tear up `f(x, y)` or a matrix row

    python -m pytest exam_eval/test_expr_match.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from exam_eval import expr_match  # noqa: E402
from exam_eval import scoring  # noqa: E402


# --------------------------------------------------------------------------
# (key, claim, why) -- the comparator MUST call these equal.
# --------------------------------------------------------------------------
MUST_MATCH = [
    # 1. Unicode math vs LaTeX macro
    (r"2\pi", "2π", "unicode pi vs macro"),
    (r"\frac{4000\pi}{3}", "4000π/3", "ita_2023_2f_0008: unicode pi inside a frac"),
    (r"\frac{\pi\sqrt{6}}{108}a^3", "pi*a**3*sqrt(6)/108", "ime_2025_26_0010 shape"),
    (r"\lambda^2", "λ^2", "unicode lambda vs macro"),
    (r"\infty", "oo", "infinity spelling"),
    (r"\theta", "theta", "greek macro to name"),

    # 2. multi-value answers: same set, different separator/packaging
    (r"b=6+\sqrt{11}, c=6-\sqrt{11}", "Tuple(6+sqrt(11), 6-sqrt(11))",
     "ita_2023_2f_0009: labelled pair vs sympy Tuple"),
    (r"z=-\frac{1}{2}+\frac{\sqrt{3}}{2}i\ \text{ou}\ z=-\frac{1}{2}-\frac{\sqrt{3}}{2}i",
     "-1/2 + I*sqrt(3)/2, -1/2 - I*sqrt(3)/2",
     "ita_2022_2f_0002: portuguese 'ou' vs comma list"),
    (r"x=\frac{\sqrt{2}}{2}\ \text{ou}\ x=-\frac{\sqrt{2}}{2}", "±sqrt(2)/2",
     "ita_2022_2f_0005: two alternatives vs a single pm term"),
    (r"(0), (X)", "{(0), (X)}", "cmi_2026_0028: bare list vs set braces"),
    (r"1+\sqrt{6},\quad 1-\sqrt{6}", "[1 - sqrt(6), 1 + sqrt(6)]",
     "order must not matter"),

    # 3. containers
    (r"\begin{pmatrix}-3 & 1\\-7 & 2\end{pmatrix}", "Matrix([[-3, 1], [-7, 2]])",
     "ime_2023_24_0001: pmatrix vs sympy Matrix"),
    (r"\{1, 2\}", "[1, 2]", "escaped set braces vs list"),

    # 4. \pm
    (r"\pm 1", "1, -1", "cmi_2022_0011: pm as a two-element set"),
    (r"\pm\frac{\sqrt{2}}{2}", "sqrt(2)/2, -sqrt(2)/2", "pm inside a frac"),

    # 5. decoration: units, named LHS, operatorname
    (r"400\pi\ \mathrm{cm}^2", "400*pi", "ita_2023_2f_0008: trailing unit"),
    (r"V=\frac{3a^3}{4}\sin\theta", "3/4*a**3*sin(theta)",
     "ime_2020_21_0006: named LHS on the key only"),
    (r"\operatorname{tr}(A)=n", "n", "operatorname-headed LHS"),
    (r"\frac{2}{19}", "2/19", "frac vs plain division"),

    # 6. nth root
    (r"\sqrt[3]{2}", "2**(1/3)", "cube root"),
    (r"\frac{3\sqrt[4]{2}}{2}", "3*2**(1/4)/2", "ita_2025_2f_0007: fourth root"),

    # 7. algebraically equal but written differently
    (r"(x+1)^2", "x**2 + 2*x + 1", "expansion"),
    (r"\frac{1}{1-s}", "1/(1 - s)", "trivial reformat"),
]


# --------------------------------------------------------------------------
# (key, claim, why) -- the comparator MUST NOT call these equal.
# --------------------------------------------------------------------------
MUST_NOT_MATCH = [
    # real model errors from the stored runs -- these are the regression guards
    (r"\frac{(p^n-1)(p^n-p)}{(p^2-1)(p^2-p)}",
     "((p**n - 1)*(p**(n-1) - 1))/((p**2 - 1)*(p - 1))",
     "cmi_2024_0022: genuinely different formula, shares a token multiset"),
    (r"\frac{\pi\sqrt{6}}{108}a^3", "pi*a**3*sqrt(6)/189",
     "ime_2025_26_0010: real error, 108 vs 189"),
    (r"-3/2", "7", "cmi_2022_0014: real error"),
    (r"1+\sqrt{6},\ 1-\sqrt{6},\ 1+\sqrt{3},\ 1-\sqrt{3}",
     "[1 + sqrt(3), 1 - sqrt(3), 1 + I*sqrt(6), 1 - I*sqrt(6)]",
     "ita_2024_2f_0005: real roots keyed, model gave two imaginary ones"),
    (r"a=\frac{164}{125},\qquad b=\frac{336}{125}", "3/7",
     "ita_2022_2f_0001: real error"),

    # near-misses that pin each loosening
    (r"\pm 1", "1", "pm expansion must not accept half the set"),
    (r"b=6+\sqrt{11}, c=6-\sqrt{11}", "6+sqrt(11)",
     "a 1-of-2 answer is not a correct 2-value answer"),
    (r"400\pi\ \mathrm{cm}^2", "400*pi*m",
     "unit stripping must not make a variable m vanish from the claim"),
    (r"x*y - x = 0", "0",
     "a real equation's LHS is part of the answer, not a label"),
    (r"f(x, y)", "f(x), y", "top-level comma split must not reach inside f(...)"),
    (r"\begin{pmatrix}-3 & 1\\-7 & 2\end{pmatrix}", "Matrix([[-3, 1], [-7, 3]])",
     "one entry differs"),
    (r"2\pi", "2", "pi must not be dropped"),
    (r"\sqrt[3]{2}", "2**(1/4)", "root degree matters"),
    (r"(x+1)^2", "(x-1)**2", "sign matters"),
]


@pytest.mark.parametrize("key,claim,why", MUST_MATCH,
                         ids=[w for _, _, w in MUST_MATCH])
def test_must_match(key, claim, why):
    assert expr_match.expressions_match(claim, key), \
        f"should have matched ({why}): key={key!r} claim={claim!r}"


@pytest.mark.parametrize("key,claim,why", MUST_NOT_MATCH,
                         ids=[w for _, _, w in MUST_NOT_MATCH])
def test_must_not_match(key, claim, why):
    assert not expr_match.expressions_match(claim, key), \
        f"should NOT have matched ({why}): key={key!r} claim={claim!r}"


# --------------------------------------------------------------------------
# The same cases through the public entry point, so a regression in
# scoring.score_response's dispatch is caught too, not just expr_match.
# --------------------------------------------------------------------------
@pytest.mark.parametrize("key,claim,why", MUST_MATCH,
                         ids=[w for _, _, w in MUST_MATCH])
def test_through_score_response(key, claim, why):
    r = scoring.score_response(f"Final Answer: {claim}", key, "Expression", 1.0, 0.0)
    assert r["is_correct"], f"score_response disagreed ({why}): {r}"


def test_no_answer_still_distinct_from_wrong():
    """An unattempted Expression cell must stay `no_answer`, not become a
    wrong answer -- the two are scored differently (no penalty vs penalty)."""
    r = scoring.score_response("I could not solve this.", r"\frac{1}{2}",
                               "Expression", 1.0, 0.25)
    assert r["status"] == "no_answer" and r["score"] == 0.0


def test_empty_and_none_are_safe():
    assert not expr_match.expressions_match("", "x")
    assert not expr_match.expressions_match(None, "x")
    assert not expr_match.expressions_match("x", None)


# --------------------------------------------------------------------------
# Decomposition, checked directly -- these are the pieces the match rests on.
# --------------------------------------------------------------------------
@pytest.mark.parametrize("text,n", [
    (r"b=6+\sqrt{11}, c=6-\sqrt{11}", 2),
    (r"\pm 1", 2),
    ("Tuple(a, b)", 2),
    ("Matrix([[1, 2], [3, 4]])", 4),
    ("f(x, y)", 1),
    (r"\frac{a}{b}", 1),
    ("2*x + 1", 1),
    (r"x=\frac{\sqrt{2}}{2}\ \text{ou}\ x=-\frac{\sqrt{2}}{2}", 2),
])
def test_decompose_arity(text, n):
    assert len(expr_match.decompose(text)) == n, expr_match.decompose(text)


# --------------------------------------------------------------------------
# EXTRACTION -- which step of a derivation carries an Expression answer.
#
# Scoring cannot fix a claim that was never pulled off the page, and on the
# stored runs 610 of 2211 Expression cells extracted nothing. Most of those are
# legitimate (218 never compiled, 197 had every answer-bearing step FAIL), but
# the routing rules below are the ones that decide, so they are pinned here.
# --------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval" / "jee-adv-evals"))


def _step(t, claimed, status="PASS"):
    return {"type": t, "claimed_result": claimed, "status": status}


@pytest.fixture(scope="module")
def hm():
    import hardset_mathtypes_runner
    return hardset_mathtypes_runner


def test_expression_takes_the_last_passing_answer_bearing_step(hm):
    steps = [_step("evaluate_expression", "intermediate"),
             _step("rewrite_expression", "final_value")]
    assert hm._extract_expression_result(steps) == "final_value"


def test_expression_ignores_a_failed_step(hm):
    """A step the verifier rejected is not a claim the model stands behind."""
    steps = [_step("rewrite_expression", "good"),
             _step("evaluate_expression", "contradicted", status="FAIL")]
    assert hm._extract_expression_result(steps) == "good"


def test_expression_falls_back_to_informal_only_when_allowed(hm):
    """CMI's 'is S a PID? / Yes' questions have no formal type that can express
    the answer, so informal_step must be admissible -- but only on request."""
    steps = [_step("informal_step", "Yes", status="UNVERIFIED")]
    assert hm._extract_expression_result(steps, allow_unverified=True) == "Yes"
    assert hm._extract_expression_result(steps, allow_unverified=False) is None


def test_expression_returns_none_when_nothing_bears_an_answer(hm):
    steps = [_step("assign_variable", "x"), _step("translate_to_formal", "blah")]
    assert hm._extract_expression_result(steps, allow_unverified=False) is None


def test_expression_extractor_runs_before_the_numeric_one(hm):
    """Regression: the JEE numeric extractor's whitelist is a few numeric step
    types, so on an Expression derivation it returned an INTERMEDIATE
    evaluate_expression several steps before the model's real final claim."""
    steps = [_step("evaluate_expression", "4/((1 - s)*(1 + s)**2)"),
             _step("rewrite_expression", "(1 - sqrt(a))*(1 + sqrt(a))**2")]
    got = hm.extract_claimed_answer_text({"step_results": steps}, "Expression")
    assert got == "(1 - sqrt(a))*(1 + sqrt(a))**2"


def test_assignment_lhs_stripped_on_both_sides(hm):
    """`k=(1-a)(1+\\sqrt a)` vs `(1-a)*(1+sqrt(a))` is the same answer."""
    r = scoring.score_response("Final Answer: (1 - a)*(1 + sqrt(a))",
                               r"k=(1-a)(1+\sqrt{a})", "Expression", 1.0, 0.0)
    assert r["is_correct"]


def test_a_real_equation_is_not_treated_as_a_label(hm):
    assert hm.strip_assignment_lhs("x*y - x = 0") == "x*y - x = 0"
    assert hm.strip_assignment_lhs("y = x**2 + 1") == "x**2 + 1"


# --------------------------------------------------------------------------
# LABEL SPACE -- a claim must be compared in the labelling its key uses.
#
# CSIR-NET numbers its options and keys them 1/2/3/4; every other exam here
# letters them. Cells produced before the prompt learned that answer A/B/C/D
# against a digit key, and since the comparator matches label tokens exactly,
# all 240 stored CSIR cells scored wrong regardless of their reasoning.
#
# The translation is a MISMATCH TEST, not a flag, so it is a no-op on runs made
# after the prompt fix and on every letter-keyed exam -- one rule that stays
# correct for a tree holding both generations of run.
# --------------------------------------------------------------------------
@pytest.mark.parametrize("claim,key,expected,why", [
    ("D", "4", "4", "letter claim against a digit key is translated"),
    ("['B', 'D']", "2,4", "2,4", "multi-label claim likewise"),
    ("2,4", "2,4", "2,4", "a post-fix run already answers in digits: no-op"),
    ("A", "B", "A", "letter key (TMUA/ITA/CMI/JEE): never touched"),
    ("N/A", "4", "N/A", "N/A is a real answer and must not become option A"),
    ("7", "3", "7", "a digit claim is left alone"),
    ("x**2+1", "4", "x**2+1", "an expression is not a label"),
])
def test_align_label_space(hm, claim, key, expected, why):
    assert hm.align_label_space(claim, key) == expected, why


@pytest.mark.parametrize("claim,key,fmt,correct", [
    ("D", "4", "SingleLetter", True),
    ("C", "3", "SingleLetter", True),
    ("A", "4", "SingleLetter", False),      # still wrong when it IS wrong
    ("['B','D']", "2,4", "MultiLetter", True),
    ("['A','B']", "2,4", "MultiLetter", False),
])
def test_score_claim_applies_label_alignment(hm, claim, key, fmt, correct):
    """score_claim is the seam every path shares -- grade_against_truth AND
    compute_intervals.py's own re-derivation, which bypasses stored `graded`.
    Aligning in only one of them made the result tables disagree with the
    results tree they were built from."""
    assert hm.score_claim(claim, key, fmt)["is_correct"] is correct
