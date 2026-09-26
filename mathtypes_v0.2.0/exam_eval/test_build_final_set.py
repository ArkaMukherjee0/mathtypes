"""Tests for the corpus-selection rules in build_final_set.

These guard what is allowed INTO the evaluation set, so a regression here
silently changes every number downstream rather than failing loudly.

Two rules are covered:

  * `--drop-non-subject` removes CSIR-NET Part A (questions 1-20), a General
    Aptitude section shared across every CSIR subject paper. Those records
    carry `subject: Mathematics` like the rest of the paper, so nothing else
    filters them, and 10 of the 40 shipped CSIR rows came from it.

  * `--exam-target` keeps the N hardest qualifying rows, and while filling the
    tier a relaxed cutoff newly admits it skips a question whose own
    translation is already kept -- these papers print every question twice, in
    English and Hindi, so without that guard the new slots go to questions the
    set already holds. It must NOT de-duplicate rows that qualified under the
    strict cutoff: those are the corpus as it already stood, and evicting 6 of
    them is a separate decision from topping the set up.

    python -m pytest exam_eval/test_build_final_set.py -q
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from exam_eval.build_final_set import _apply_targets, _is_non_subject  # noqa: E402


class _Q:
    """The two fields the selection rules read off a data.Question."""
    def __init__(self, exam, question_number):
        self.exam = exam
        self.question_number = question_number


def _row(qid, qnum, wrong, paper="p1", exam="csir_net"):
    return {"question_id": qid, "_question_number": str(qnum),
            "num_incorrect": wrong, "paper": paper, "exam": exam}


# --------------------------------------------------------------------------
# non-subject sections
# --------------------------------------------------------------------------
@pytest.mark.parametrize("qnum,expected", [
    (1, True), (8, True), (20, True),     # Part A: General Aptitude
    (21, False), (60, False), (120, False),  # Parts B and C: mathematics
])
def test_csir_part_a_is_non_subject(qnum, expected):
    assert _is_non_subject(_Q("csir_net", qnum)) is expected


def test_other_exams_have_no_non_subject_section():
    for exam in ("oxford_tmua", "brazil_ime", "brazil_ita", "cmi_entrance_msc_phd"):
        assert _is_non_subject(_Q(exam, 1)) is False


def test_unparseable_question_number_is_not_dropped():
    """A malformed question_number must not silently delete a question."""
    assert _is_non_subject(_Q("csir_net", "")) is False
    assert _is_non_subject(_Q("csir_net", None)) is False


# --------------------------------------------------------------------------
# --exam-target
# --------------------------------------------------------------------------
STRICT = 12

# a_en/b_hi are a translation pair that BOTH qualified under the strict cutoff.
# d_en/e_hi are a pair that only the relaxed cutoff admits.
ROWS = [
    _row("a_en", 5, 14), _row("b_hi", 5, 13),
    _row("c_hi", 9, 12),
    _row("d_en", 30, 11), _row("e_hi", 30, 11),
    _row("f_hi", 31, 10),
]


def _kept(rows, target, strict=STRICT):
    st = Counter()
    return [r["question_id"] for r in _apply_targets(list(rows), {"csir_net": target},
                                                     strict, st)], st


def test_target_keeps_the_hardest_and_honours_the_cap():
    ids, _ = _kept(ROWS, 3)
    assert ids == ["a_en", "b_hi", "c_hi"]


def test_strict_tier_translation_pair_survives():
    """The pre-existing pair is corpus, not padding -- it must not be evicted."""
    ids, _ = _kept(ROWS, 5)
    assert "a_en" in ids and "b_hi" in ids


def test_relaxed_tier_skips_its_own_translation_twin():
    ids, st = _kept(ROWS, 5)
    assert "d_en" in ids and "e_hi" not in ids
    assert st[("skipped_translation_twin", "csir_net")] == 1


def test_target_larger_than_pool_is_a_noop_but_still_dedupes_new_tier():
    ids, _ = _kept(ROWS, 99)
    assert ids == ["a_en", "b_hi", "c_hi", "d_en", "f_hi"]


def test_untargeted_exams_pass_through_untouched():
    rows = ROWS + [_row("ime_1", 1, 3, exam="brazil_ime")]
    st = Counter()
    kept = _apply_targets(list(rows), {"csir_net": 2}, STRICT, st)
    assert sorted(r["question_id"] for r in kept) == ["a_en", "b_hi", "ime_1"]


def test_selection_is_deterministic():
    """Ties break on question_id, so a rebuild reproduces the same manifest."""
    tied = [_row("z_hi", 1, 10), _row("a_hi", 2, 10), _row("m_hi", 3, 10)]
    first, _ = _kept(tied, 2)
    assert first == ["a_hi", "m_hi"]
    assert _kept(list(reversed(tied)), 2)[0] == first
