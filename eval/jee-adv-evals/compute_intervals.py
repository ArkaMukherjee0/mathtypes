"""
95% confidence intervals for the hard-subset result tables.

WHY A CLUSTER BOOTSTRAP AND NOT A BINOMIAL INTERVAL
---------------------------------------------------
Each model/method is measured on Q questions repeated over R runs, giving
Q*R scored cells. Treating those cells as Q*R independent Bernoulli trials
and building a normal/Wilson interval on them is wrong here, and wrong in the
direction that flatters the result: the R cells for one question are strongly
dependent. A question the model always gets right contributes R successes, a
question it never gets contributes R failures, and the runs of a question
mostly agree -- so the effective sample size is much closer to Q than to Q*R,
and a naive interval is roughly sqrt(R) too narrow.

What actually varies, and what a reader wants an interval over, is two things
at once: which questions happened to land in the hard subset, and run-to-run
stochasticity within a question. A nonparametric bootstrap that resamples
QUESTIONS (carrying all of that question's runs along) captures both, needs no
normality assumption, and stays valid when runs-per-question is uneven -- which
it is, for the partially-finished models.

The alternative worth naming: computing one accuracy per run and taking a
t-interval across the R run means. That isolates run variance but throws away
question variance entirely, and with R=3 it rests on 2 degrees of freedom
(t* = 4.303), so it is both narrower in the wrong way and wildly unstable.
Reported here as `across_runs` for comparison, never as the headline.

Intervals are reported as a symmetric half-width around the point estimate --
"(mid taken)" -- i.e. (hi - lo) / 2. Bootstrap intervals on proportions are
mildly asymmetric near 0 or 1; `skew` reports the worst asymmetry so a
misleading symmetrisation is visible rather than hidden.

THE TWO METRICS
---------------
`--metric accuracy` (default) is the hard-subset accuracy table: how often the
method reached the right answer. `--metric failure` is the unfamiliar-problem
analysis: of the attempts that were not lost to a transport error, on how many
did the model manage to produce a machine-gradable typed result at all? That
question is invisible to accuracy, which cannot tell "solved it wrong" apart
from "never managed to state it" -- and on an unfamiliar syllabus those are
different failures with different fixes. Each cell falls in exactly one bucket,
in order: nocomp (mt_code never compiled -> could not state the problem in the
type vocabulary), noclaim (compiled, but no step carried a final answer),
informl (an answer, but only inside an UNVERIFIED informal_step -- it dropped
out of the type system into prose), formal (a real machine-checked answer,
right or wrong). unfamiliar = 1 - formal. The `1stpass` column is the same rate
measured on the model's FIRST attempt, so the gap to `unfam` is what the
self-correction loop actually bought. The failure table covers MathTypes only:
no baseline emits a typed report there is anything to bucket.

POOLING
-------
`--pooled` adds one table over every exam at once, and `--only-pooled` prints
just that. Pooling is question-weighted (each question counts once, so the
larger exams carry more weight); the `macro` column gives each exam equal
weight instead. Watch the `exams` column -- a row covering 1 exam and a row
covering 5 are not comparable, and a model that only ran on the exams it is
good at will look better than it is.

INTERVALS
---------
`--interval ci95` (default) reports the 95% cluster-bootstrap interval as a
symmetric half-width; `--interval se` reports one cluster-robust standard error
instead. Both come off the same resampling distribution over questions, so the
switch changes only the width quoted, never the point estimate.

Usage (from eval/jee-adv-evals/):
    python compute_intervals.py                          # accuracy, every exam,
                                                         #   + pooled section
    python compute_intervals.py --no-pooled              # per-exam tables only
    python compute_intervals.py --metric failure         # unfamiliar-problem rate
    python compute_intervals.py --metric both            # everything
    python compute_intervals.py --interval se            # only the SE column
    python compute_intervals.py --exam brazil_ita        # one exam
    python compute_intervals.py --only-pooled --metric both
    python compute_intervals.py --bootstrap 50000        # tighter bootstrap

CLAIM POLICY
------------
--claim-policy decides which questions may have their final answer carried by
an UNVERIFIED `informal_step` -- prose, not a machine-checked step.
    any             every question (the default)
    unformalizable  only questions whose answer key is a yes/no verdict that no
                    step type can express, so a formal-only policy would score
                    them wrong however the model behaved
    formal          none; only machine-verified claims count
The failure-mode table prints `unfam` under the active policy and `strict`
alongside it, so the number of cells a permissive policy is admitting is always
visible rather than folded into the headline.
"""


from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT / "mathtypes_v0.2.0"))

import hardset_mathtypes_runner as hm  # noqa: E402
from exam_eval import scoring as ee_scoring  # noqa: E402

V2 = REPO_ROOT / "mathtypes_v0.2.0"
COT_ROOT = V2 / "exam_eval" / "results_hardset" / "hardset-v1"
BL_ROOT = V2 / "baselines" / "results_baselines" / "bl-hardset-v1"
MT_ROOT = Path(__file__).resolve().parent / "results_hardset_mathtypes"

# Each exam's MathTypes cells live under their own run tag. CMI, IME and ITA
# were run together in one sweep, so they share a tag and are separated by the
# `exam` field on each cell.
# A value may be one tag or several. Several is not a nicety: a run launched
# without --exams, or against the wrong --run-tag, files its cells under
# whatever tag it was given while still compiling each question against its own
# exam's registry (the runner resolves the registry per EXAM, not per tag). So
# the CSIR Gemma/GLM/Muse runs landed in mt-audited-jee-22T75Th and were
# perfectly valid but invisible to a single-tag lookup. Every cell carries its
# own `exam`, which is what actually selects it below, so unioning tags can only
# find more of the same exam -- never mix exams.
# Kept in step with hardset_mathtypes_runner.DEFAULT_RUN_TAG_FOR_EXAM, which is
# now the single place a run decides where an exam's cells go. migrate_run_tags
# has brought the tree into line, so each exam reads from exactly one tag again.
EXAM_TAGS = {
    "jee_advanced": ["mt-audited-jee-22T75Th"],
    "oxford_tmua": ["mt-audited-tmua-26T56Th"],
    "cmi_entrance_msc_phd": ["mt-audited-cmi"],
    "brazil_ime": ["mt-audited-ime"],
    "brazil_ita": ["mt-audited-ita"],
    "csir_net": ["mt-audited-csir"],
}
EXAMS = list(EXAM_TAGS)

# The same method with both fixes of hardset_mathtypes_runner --no-answer-header
# --require-answer. Its tags are derived from the runner's own naming rule
# (production tag + "-noheader"), so the two cannot drift apart. Models that
# have not been run under the fixes simply show "—" in this row.
NOHEADER_LABEL = "MathTypes (dropped header)"
EXAM_TAGS_NOHEADER = {e: [hm.fixed_run_tag(e)] for e in EXAM_TAGS}

# Whether a prose `informal_step` may carry the final claim. ON by default
# (--claim-policy any): some questions -- CMI's Yes/No proof questions above all
# -- have no formal type that can express their answer, so a formal-only policy
# scores them wrong by construction. --claim-policy formal reproduces the strict
# number, and the failure-mode table's `informl` column shows exactly how many
# cells the permissive policy is admitting, so the difference stays auditable.
ALLOW_UNVERIFIED = True

# Questions whose ANSWER KEY is a yes/no/true/false verdict (or N/A) rather than
# a value. No step type in the registry can express "S is not a PID" as a
# claimed_result, so under a formal-only policy these are wrong by construction
# no matter what the model does -- the failure is the benchmark's, not the
# model's. This set is what --claim-policy unformalizable admits prose for.
_VERDICT_KEYS = {"yes", "no", "true", "false", "n/a"}


def _unformalizable_uids() -> "set[str]":
    out = set()
    for uid, t in TRUTH.items():
        if (t.get("correct_answer") or "").strip().lower() in _VERDICT_KEYS:
            out.add(uid)
    return out


UNFORMALIZABLE = None  # populated in main() once TRUTH is loaded


def _allow_for(uid: "str | None") -> bool:
    """Whether THIS question may have its final claim carried by prose."""
    if CLAIM_POLICY == "formal":
        return False
    if CLAIM_POLICY == "any":
        return True
    return uid in (UNFORMALIZABLE or ())


CLAIM_POLICY = "any"

# A model/exam cell is only reported when the run that produced it actually
# covered enough of the question set. A run aborted partway through leaves a
# non-random PREFIX of the question order, so its accuracy is not an estimate
# of anything -- reporting nemotron's 8-of-17 CMI cells as "0.0 +/- 0.0"
# implied a measured zero where there was really no measurement.
MIN_QUESTION_COVERAGE = 0.5

METHODS = ["CoT", "PoT", "PS", "PedCoT", "SelfCheck", "SymCode", "MathTypes", NOHEADER_LABEL]
MODELS = ["gemma-4-31b", "qwen-3-6-27b", "qwen-3-8-27b",
          "nemotron-3-nano-omni-30b-a3b-reasoning", "glm-5.3-flash",
          "muse-spark-1.3-contributor", "gemini-3.8-flash"]
# union-alpha ("Pareto 26.9") is dropped from every table: an OpenRouter
# stealth listing whose underlying model can change without its id changing,
# so none of its cells are reproducible. Its result files are left on disk.

# The eval manifest is the source of truth for exam_eval ground truth. Stored
# baseline cells snapshot whatever key/format was current when they were
# written, so a cell written before the 2026-09-17 TMUA correction still
# carries answer_format=MultiLetter and correct_answer='C1'. Re-score those
# from the model's stored response_text rather than trusting the snapshot.
def manifest_truth() -> "dict[str, dict]":
    import csv
    out = {}
    if hm.MANIFEST.exists():
        for r in csv.DictReader(open(hm.MANIFEST, encoding="utf-8")):
            out[r["uid"]] = {"answer_format": (r.get("answer_format") or "").strip(),
                             "correct_answer": r.get("correct_answer", ""),
                             "question_type": (r.get("question_type") or "").strip()}
    return out


TRUTH = manifest_truth()


# Every collector walks a whole result tree, and the callers ask for the same
# (root, exam) repeatedly -- print_accuracy, the pooled table, the markdown grid
# and the Pareto plot each re-request all 6 methods x 6 exams. Without a cache
# that is ~36 full scans of a 5,000-cell tree per invocation, which is why the
# plot took twenty minutes. The results are pure functions of what is on disk
# and nothing mutates the tree mid-run, so memoizing is safe for the life of the
# process.
_CELL_CACHE: dict = {}


def _baseline_cells(root: Path, exam: str) -> "dict[str, list[tuple[str, bool]]]":
    """model -> [(question_id, is_correct)], re-scored against the manifest."""
    key = ("bl", str(root), exam, CLAIM_POLICY)
    if key not in _CELL_CACHE:
        _CELL_CACHE[key] = _baseline_cells_uncached(root, exam)
    return _CELL_CACHE[key]


def _baseline_cells_uncached(root: Path, exam: str) -> "dict[str, list[tuple[str, bool]]]":
    out: "dict[str, list]" = defaultdict(list)
    for f in root.rglob("*.json"):
        try:
            c = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        q, meta = c.get("question") or {}, c.get("_meta") or {}
        if q.get("exam") != exam and not (exam == "jee_advanced" and q.get("source") == "jee_advanced"):
            continue
        model = meta.get("model_slug")
        # Cluster on `uid`, never `question_id`. For jee_advanced rows
        # question_id is a within-paper label like "Numerical_q5", which
        # repeats across years and papers: clustering on it merged the 35 hard
        # JEE questions into 16 groups, silently pooling unrelated questions
        # into one bootstrap unit and distorting every JEE interval. `uid`
        # carries paper, year and page, so it is unique per question.
        qid = q.get("uid") or q.get("question_id")
        if not model or not qid:
            continue
        # The manifest defines the evaluated set. A stored exam_eval cell for a
        # uid it does not list is left over from an earlier cut of the hard
        # subset: keeping it scored CMI's CoT on 18 questions while every other
        # method was scored on the manifest's 17.
        if q.get("source") == "exam_eval" and TRUTH and q.get("uid") not in TRUTH:
            continue
        out[model].append((qid, _baseline_ok(c)))
    return out


def _baseline_ok(c: dict) -> bool:
    """A baseline cell's verdict under STRICT format grading.

    Every baseline row, on every exam, is re-graded from its stored response
    with scoring.score_response_strict against the manifest key: an answer
    counts only in the form the exam and prompt require (see that function).
    Expression rows keep the equivalence matcher. The stored `is_correct` is
    never trusted: cells were written under different scorers and policies
    (gemini-3.8-flash's JEE cells under `exam-native`, the rest under the old
    strict path), and a table must put every baseline on one rule.
    MathTypes (_cell_ok) is graded by its own path and is not affected.
    """
    q = c.get("question") or {}
    truth = TRUTH.get(q.get("uid") or "") or {}
    key = truth.get("correct_answer") or q.get("correct_answer", "")
    fmt = truth.get("answer_format", q.get("answer_format", ""))
    return bool(ee_scoring.score_response_strict(
        c.get("response_text") or "", key, fmt)["is_correct"])


def _qtype_fmt(c: dict) -> "tuple[str, str, str]":
    """(question_type, answer_format, correct_answer) for a MathTypes cell,
    with the manifest overriding whatever the cell snapshotted at write time."""
    qtype = c.get("question_type", "MCQ-Single")
    answer = c.get("correct_answer", "")
    fmt = c.get("answer_format") or hm.QTYPE_TO_FORMAT.get(qtype, "")
    truth = TRUTH.get(c.get("uid") or "")
    if truth and truth["answer_format"]:
        fmt = truth["answer_format"]
        answer = truth["correct_answer"]
        qtype = hm.FORMAT_TO_QTYPE.get(fmt, qtype)
    elif truth and truth["question_type"] in hm.QTYPE_TO_FORMAT and truth["question_type"] != qtype:
        # JEE rows carry no answer_format, so the manifest's question_type is
        # the truth. Six 2023 P1 multi-select questions were snapshotted as
        # MCQ-Single by the runner's JEE source CSVs, which made a correct
        # select_multiple_answers claim ungradeable. MathTypes only: baselines
        # (_baseline_ok) never read question_type.
        qtype = truth["question_type"]
        fmt = hm.QTYPE_TO_FORMAT[qtype]
    return qtype, fmt, answer


def _is_api_error(c: dict) -> bool:
    """Cut short by an API/transport failure -- measures the provider, not the
    model, so it is excluded from every denominator and counted separately."""
    return c.get("final_verdict") == "LLM_ERROR" or any(
        p.get("verdict") == "LLM_ERROR" or p.get("error") for p in c.get("passes", []))


def _last_report(c: dict) -> "dict | None":
    for p in reversed(c.get("passes", [])):
        if "report_data" in p:
            return p["report_data"]
    return None


# ---------------------------------------------------------------------------
# FAILURE-MODE BUCKETS  ("unfamiliar problem" analysis)
# ---------------------------------------------------------------------------
# The question this answers: on how many problems did the model manage to
# produce a machine-gradable typed result at all, and where did it fall off?
# Accuracy alone cannot tell "got it wrong" apart from "never expressed it",
# and on an unfamiliar syllabus those are completely different failures.
#
# The ladder, in order -- each cell lands in exactly one bucket:
#
#   compile_error   No pass ever produced a verification report. The model's
#                   mt_code did not compile against the exam's registry, so it
#                   could not state the problem in the type vocabulary at all.
#                   The strongest unfamiliarity signal there is.
#   no_claim        It compiled, but no step carries an extractable final
#                   answer -- reasoning that never lands anywhere.
#   informal_only   A final answer exists, but only inside an UNVERIFIED
#                   `informal_step`: the model dropped out of the type system
#                   into prose to say it. A soft failure -- an answer, but not
#                   a verified one.
#   formal          A final answer extracted from a PASSing formal step. This
#                   is "managed to create a result"; it may still be wrong.
#
# unfamiliar_rate = 1 - formal_rate, i.e. everything above `formal`.
BUCKETS = ["formal", "informal_only", "no_claim", "compile_error"]

# Buckets that yielded NO usable final answer. `informal_only` is in this set
# only under --claim-policy formal; under the default it counts as a result,
# so it is reported in its own column rather than as a failure.
_NO_RESULT_STRICT = {"informal_only", "no_claim", "compile_error"}
_NO_RESULT_ANY = {"no_claim", "compile_error"}


def _no_result_set():
    return _NO_RESULT_ANY if ALLOW_UNVERIFIED else _NO_RESULT_STRICT


def _bucket(report: "dict | None", qtype: str, allow: bool = True) -> str:
    if report is None:
        return "compile_error"
    if hm.extract_claimed_answer_text(report, qtype, allow_unverified=False):
        return "formal"
    if allow and hm.extract_claimed_answer_text(report, qtype, allow_unverified=True):
        return "informal_only"
    return "no_claim"


def _failure_cells(exam: str, first_pass: bool = False) -> "dict[str, list]":
    """model -> [(uid, bucket)], plus model -> api_error count under key ''.

    `first_pass` scores the model's FIRST attempt instead of its state after
    self-correction, so the two can be compared: the gap between them is what
    the correction loop actually bought.
    """
    tags = EXAM_TAGS[exam]
    if isinstance(tags, str):
        tags = [tags]
    out: "dict[str, list]" = defaultdict(list)
    dropped: "dict[str, int]" = defaultdict(int)
    roots = [MT_ROOT / t for t in tags]
    roots = [r for r in roots if r.exists()]
    if not roots:
        return out, dropped
    for model_dir in sorted((p for r in roots for p in r.iterdir() if p.is_dir()),
                            key=lambda p: p.name):
        for run_dir in sorted(model_dir.glob("run_*")):
            for prob in sorted(p for p in run_dir.iterdir() if p.is_dir()):
                rp = prob / "result.json"
                if not rp.exists():
                    continue
                c = json.loads(rp.read_text(encoding="utf-8"))
                if (c.get("exam") or "jee_advanced") != exam:
                    continue
                if _is_api_error(c):
                    dropped[model_dir.name] += 1
                    continue
                qtype, _, _ = _qtype_fmt(c)
                passes = c.get("passes", [])
                if first_pass:
                    rep = passes[0].get("report_data") if passes else None
                else:
                    rep = _last_report(c)
                qid = c.get("uid") or c.get("problem_id", prob.name)
                out[model_dir.name].append(
                    (qid, _bucket(rep, qtype, _allow_for(c.get("uid")))))
    return out, dropped


def _cell_ok(c: dict) -> bool:
    """Whether a MathTypes cell is correct, under the CURRENT grading code.

    `graded` in a result.json was computed when the cell was written, so it is
    only as good as the extractor and the answer key of that moment. The JEE
    tag in particular was written before the `select_multiple_answers` name fix
    and still stores `no_answer` for every MCQ-Multiple cell.

    Where the stored verification report carries `claimed_result`, re-derive
    the verdict from it: that replays the real extraction against current
    ground truth, costs nothing, and needs no recompile. Where it does not
    (reports written by the verifier during the window when it dropped that
    field), fall back to `graded` -- which for those cells has already been
    repaired on disk by regrade_results.py.
    """
    rep = _last_report(c)
    steps = (rep or {}).get("step_results") or []
    if not steps or not any("claimed_result" in s for s in steps):
        return bool((c.get("graded") or {}).get("is_correct"))

    qtype, fmt, answer = _qtype_fmt(c)
    claimed = hm.extract_claimed_answer_text(
        rep, qtype, allow_unverified=_allow_for(c.get("uid")))
    if not claimed:
        return False
    return bool(hm.score_claim(claimed, answer, fmt).get("is_correct"))


def _mathtypes_cells(exam: str, tag_map: "dict | None" = None) -> "dict[str, list[tuple[str, bool]]]":
    tag_map = tag_map or EXAM_TAGS
    key = ("mt", exam, CLAIM_POLICY, id(tag_map))
    if key not in _CELL_CACHE:
        _CELL_CACHE[key] = _mathtypes_cells_uncached(exam, tag_map)
    return _CELL_CACHE[key]


def _mathtypes_cells_uncached(exam: str, tag_map: "dict | None" = None) -> "dict[str, list[tuple[str, bool]]]":
    """model -> [(question_id, is_correct)] from the MathTypes eval tree.

    Cells cut short by an API/transport failure are dropped, not counted as
    wrong: they measure the provider, not the model (per the --fix rationale in
    hardset_mathtypes_runner.py).
    """
    tags = (tag_map or EXAM_TAGS)[exam]
    if isinstance(tags, str):
        tags = [tags]
    out: "dict[str, list]" = defaultdict(list)
    for tag in tags:
        root = MT_ROOT / tag
        if not root.exists():
            continue
        _collect_mathtypes(root, exam, out)
    return out


def _collect_mathtypes(root: Path, exam: str, out: "dict[str, list]") -> None:
    for model_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for run_dir in sorted(model_dir.glob("run_*")):
            for prob in sorted(p for p in run_dir.iterdir() if p.is_dir()):
                rp = prob / "result.json"
                if not rp.exists():
                    continue
                try:
                    c = json.loads(rp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if (c.get("exam") or "jee_advanced") != exam:
                    continue
                if _is_api_error(c):
                    continue
                # Cluster on `uid`, the same key _baseline_cells uses. The
                # MathTypes tree stores it alongside a `problem_id` that spells
                # the same question differently ("exam_eval__cmi_2022_0004" vs
                # "exam_eval:cmi_2022_0004"), so keying on problem_id gave the
                # two methods incomparable question universes for one exam.
                qid = c.get("uid") or c.get("problem_id", prob.name)
                # The manifest defines the evaluated set, for MathTypes exactly
                # as it does for the baselines in _baseline_cells. Without this
                # the two methods are scored on different question universes
                # whenever the hard subset is recut: the CSIR rebuild dropped
                # 10 Part A questions and added 10 mathematics ones, so a
                # MathTypes tag run before it still holds cells for questions
                # the manifest no longer lists, while the baselines are already
                # filtered to the new set. Q in the printed table then says how
                # much of the CURRENT set this tag actually covers.
                if (c.get("source") == "exam_eval" and TRUTH and qid not in TRUTH):
                    continue
                out[model_dir.name].append((qid, _cell_ok(c)))


def cluster_bootstrap(cells, B=20000, seed=20260917):
    """Percentile bootstrap over QUESTIONS.

    Returns (point, lo, hi, n_q, n_cells, se), where `se` is the standard
    deviation of the bootstrap draws -- the cluster-robust standard error of
    the point estimate. It is the SAME resampling distribution the percentile
    interval is read off, so reporting "+/- 1 SE" instead of a 95% interval
    changes only the width quoted, never the estimate or the clustering.

    `cells` is [(question_id, value)] where value is a bool or a 0/1 float.
    """
    by_q: "dict[str, list]" = defaultdict(list)
    for qid, ok in cells:
        by_q[qid].append(ok)
    qs = list(by_q)
    n_cells = sum(len(v) for v in by_q.values())
    if not qs or n_cells == 0:
        return None
    point = sum(sum(v) for v in by_q.values()) / n_cells
    rng = random.Random(seed)
    k = len(qs)
    draws = []
    for _ in range(B):
        num = den = 0
        for _ in range(k):
            v = by_q[qs[rng.randrange(k)]]
            num += sum(v); den += len(v)
        draws.append(num / den)
    m = sum(draws) / B
    se = (sum((d - m) ** 2 for d in draws) / (B - 1)) ** .5
    draws.sort()
    lo = draws[int(.025 * B)]
    hi = draws[min(int(.975 * B), B - 1)]
    return point, lo, hi, k, n_cells, se


# Both spread columns come off the SAME bootstrap draws: +/-CI95 is the
# percentile interval's half-width, +/-1SE is the standard deviation of those
# draws. They answer different questions -- the interval is where the estimate
# plausibly lies, the SE is the input to a significance test or a pooled
# comparison -- so the default prints both rather than making you pick.
def spread_headers(mode):
    if mode == "ci95":
        return ["+/-CI95"]
    if mode == "se":
        return ["+/-1SE"]
    return ["+/-CI95", "+/-1SE"]


def spread_cols(point, lo, hi, se, mode):
    """Formatted spread column(s) for one row, matching spread_headers(mode)."""
    ci95 = (hi - lo) / 2 * 100
    se_pct = se * 100
    vals = {"ci95": [ci95], "se": [se_pct]}.get(mode, [ci95, se_pct])
    return " ".join(f"{v:8.1f}" for v in vals)


def spread_head(mode):
    """Header cell(s) for the spread column(s), aligned to spread_cols."""
    return " ".join(f"{h:>8s}" for h in spread_headers(mode))


def across_runs(cells):
    """Point estimate and t-interval across per-run accuracies. Diagnostic only."""
    by_q = defaultdict(list)
    for qid, ok in cells:
        by_q[qid].append(ok)
    r = max((len(v) for v in by_q.values()), default=0)
    if r < 2:
        return None
    runs = []
    for i in range(r):
        vals = [v[i] for v in by_q.values() if len(v) > i]
        if vals:
            runs.append(sum(vals) / len(vals))
    if len(runs) < 2:
        return None
    m = sum(runs) / len(runs)
    var = sum((x - m) ** 2 for x in runs) / (len(runs) - 1)
    tstar = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(len(runs), 2.262)
    return m, tstar * (var / len(runs)) ** .5


def _sources(exam):
    return {
        "CoT": lambda: _baseline_cells(COT_ROOT, exam),
        "PoT": lambda: _baseline_cells(BL_ROOT / "pot", exam),
        "PS": lambda: _baseline_cells(BL_ROOT / "ps", exam),
        "PedCoT": lambda: _baseline_cells(BL_ROOT / "pedcot", exam),
        "SelfCheck": lambda: _baseline_cells(BL_ROOT / "selfcheck", exam),
        "SymCode": lambda: _baseline_cells(BL_ROOT / "symcode", exam),
        "MathTypes": lambda: _mathtypes_cells(exam),
        NOHEADER_LABEL: lambda: _mathtypes_cells(exam, EXAM_TAGS_NOHEADER),
    }


def _universe(got_all):
    """How many distinct questions a COMPLETE run of this exam covers, taken
    from the data: the most any single method/model actually reached."""
    return max((len({q for q, _ in cells}) for by_model in got_all.values()
                for cells in by_model.values() if cells), default=0)


def print_accuracy(exam, B, mode, title=None):
    got_all = {m: _sources(exam)[m]() for m in METHODS}
    universe = _universe(got_all)
    print("=" * 104)
    print(f"  {title or exam}   ({universe} questions in the hard subset)")
    print("=" * 104)
    print(f"  {'method':10s} {'model':40s} {'acc':>7s} {spread_head(mode)} "
          f"{'Q':>4s} {'cells':>6s} {'skew':>6s} {'across-runs':>14s}")
    for method in METHODS:
        for model in MODELS:
            cells = got_all[method].get(model)
            if not cells:
                continue
            res = cluster_bootstrap(cells, B=B)
            if res is None:
                continue
            point, lo, hi, nq, nc, se = res
            if universe and nq < MIN_QUESTION_COVERAGE * universe:
                print(f"  {method:10s} {model:40s} {'--':>7s}  (only {nq} of "
                      f"{universe} questions reached; partial run, not reported)")
                continue
            skew = abs((hi - point) - (point - lo)) / 2
            ar = across_runs(cells)
            ar_s = f"{ar[0]*100:5.1f}+-{ar[1]*100:4.1f}" if ar else "     --"
            print(f"  {method:10s} {model:40s} {point*100:6.1f}% "
                  f"{spread_cols(point, lo, hi, se, mode)} {nq:4d} {nc:6d} "
                  f"{skew*100:5.1f} {ar_s:>14s}")
    print()


def failure_rows(exam, B, first_pass=False):
    """Failure-mode buckets for MathTypes -- the only method that emits a typed
    verification report there is anything to bucket."""
    got, dropped = _failure_cells(exam, first_pass=first_pass)
    universe = _universe({"MathTypes": {m: [(q, True) for q, _ in c]
                                       for m, c in got.items()}})
    out = []
    for model in MODELS:
        cells = got.get(model)
        if not cells:
            continue
        # `unfam` = produced no result at all under the ACTIVE claim policy;
        # `strict` = produced no machine-verified result, always formal-only.
        _NO_RESULT = _no_result_set()
        res = cluster_bootstrap([(q, b in _NO_RESULT) for q, b in cells], B=B)
        if res is None:
            continue
        point, lo, hi, _nq, _nc, se = res
        strict = cluster_bootstrap([(q, b != "formal") for q, b in cells], B=B)
        nq = len({q for q, _ in cells})
        out.append({
            "model": model, "n": len(cells), "nq": nq, "universe": universe,
            "dropped": dropped.get(model, 0), "counts": Counter(b for _, b in cells),
            "unfamiliar": point, "lo": lo, "hi": hi, "se": se,
            "strict": strict[0] if strict else None,
            "partial": bool(universe and nq < MIN_QUESTION_COVERAGE * universe),
        })
    return out


_FAIL_LEGEND = (
    "  unfamiliar = share of usable attempts that produced NO formally-extracted\n"
    "  answer, i.e. everything except `formal`. nocomp: mt_code never compiled.\n"
    "  noclaim: compiled but no step carried a final answer. informl: an answer,\n"
    "  but only inside an UNVERIFIED informal_step. 1stpass: the same unfamiliar\n"
    "  rate measured on the FIRST attempt -- the drop to `unfam` is what the\n"
    "  self-correction loop bought. apierr: transport failures, excluded entirely."
)


def print_failure(exam, B, mode, title=None):
    final = {r["model"]: r for r in failure_rows(exam, B, first_pass=False)}
    first = {r["model"]: r for r in failure_rows(exam, B, first_pass=True)}
    if not final:
        return
    print("=" * 104)
    print(f"  {title or exam} -- FAILURE MODES (MathTypes typed pipeline)")
    print("=" * 104)
    print(_FAIL_LEGEND)
    print(f"  {'model':40s} {'unfam':>7s} {spread_head(mode)} {'strict':>7s} "
          f"{'formal':>7s} {'informl':>7s} {'noclaim':>7s} {'nocomp':>7s} "
          f"{'1stpass':>8s} {'cells':>6s} {'apierr':>7s}")
    for model in MODELS:
        r = final.get(model)
        if not r:
            continue
        if r["partial"]:
            print(f"  {model:40s} {'--':>7s}  (only {r['nq']} of {r['universe']} "
                  f"questions reached; partial run, not reported)")
            continue
        c, n = r["counts"], r["n"]
        fp = first.get(model)
        fp_s = f"{fp['unfamiliar']*100:6.1f}%" if fp else "     --"
        st = f"{r['strict']*100:6.1f}%" if r["strict"] is not None else "     --"
        print(f"  {model:40s} {r['unfamiliar']*100:6.1f}% "
              f"{spread_cols(r['unfamiliar'], r['lo'], r['hi'], r['se'], mode)} "
              f"{st:>7s} "
              f"{c['formal']/n*100:6.1f}% {c['informal_only']/n*100:6.1f}% "
              f"{c['no_claim']/n*100:6.1f}% {c['compile_error']/n*100:6.1f}% "
              f"{fp_s:>8s} {n:6d} {r['dropped']:7d}")
    print()


def _pool(per_exam_cells):
    """Union of cells across exams, each question id namespaced by its exam so
    two exams can never collide on a question id."""
    pooled = []
    for exam, cells in per_exam_cells.items():
        pooled.extend((f"{exam}::{q}", v) for q, v in cells)
    return pooled


_POOL_LEGEND = (
    "  Question-weighted: every question counts once regardless of which exam it\n"
    "  came from, so the larger exams carry more weight. `exams` is how many exams\n"
    "  that row actually covers -- rows with different counts are NOT measuring the\n"
    "  same thing, and a model present on only the easy exams will look better than\n"
    "  it is. `macro` averages the per-exam rates instead, giving each exam equal\n"
    "  weight. Partial runs are excluded exam-by-exam before pooling."
)


def print_pooled_accuracy(exams, B, mode):
    per = {e: {m: _sources(e)[m]() for m in METHODS} for e in exams}
    univ = {e: _universe(per[e]) for e in exams}
    print("=" * 104)
    print("  POOLED ACROSS EXAMS -- accuracy")
    print("=" * 104)
    print(_POOL_LEGEND)
    print(f"  {'method':10s} {'model':40s} {'acc':>7s} {spread_head(mode)} "
          f"{'macro':>7s} {'exams':>6s} {'Q':>4s} {'cells':>6s}")
    for method in METHODS:
        for model in MODELS:
            got = {}
            for e in exams:
                cells = per[e][method].get(model)
                if not cells:
                    continue
                nq = len({q for q, _ in cells})
                if univ[e] and nq < MIN_QUESTION_COVERAGE * univ[e]:
                    continue
                got[e] = cells
            if not got:
                continue
            res = cluster_bootstrap(_pool(got), B=B)
            if res is None:
                continue
            point, lo, hi, nq, nc, se = res
            parts = [r[0] for r in (cluster_bootstrap(c, B=2000)
                                    for c in got.values()) if r]
            macro = sum(parts) / len(parts) if parts else 0.0
            print(f"  {method:10s} {model:40s} {point*100:6.1f}% "
                  f"{spread_cols(point, lo, hi, se, mode)} {macro*100:6.1f}% "
                  f"{len(got):6d} {nq:4d} {nc:6d}")
    print()


# ═══════════════════════════════════════════════════════════════════
# MARKDOWN GRID (--markdown)
# ═══════════════════════════════════════════════════════════════════
# The method x model layout the result tables are written in, as opposed to the
# long-form diagnostic tables above. Deliberately carries the same two
# qualifiers on every cell, because without them the grid invites exactly the
# comparison it cannot support:
#   n=N  -- runs behind the cell. A single-run cell on 17 questions does not
#           separate 47% from 35%.
#   Q=N  -- questions reached, printed whenever it differs from the exam's modal
#           coverage. Rows at different Q are measured on different question
#           sets and are NOT comparable to each other.

MODEL_LABELS = {
    "gemma-4-31b": "Gemma 4 31B",
    "qwen-3-6-27b": "Qwen 3.6 27B",
    "qwen-3-8-27b": "Qwen 3.8 27B",
    "nemotron-3-nano-omni-30b-a3b-reasoning": "Nemotron 3 Nano Omni 30B",
    "union-alpha": "Pareto 26.9",
    "glm-5.3-flash": "GLM 5.3 Flash",
    "muse-spark-1.3-contributor": "Muse Spark 1.3",
    "gemini-3.8-flash": "Gemini 3.8 Flash",
}

# Column order for the grid, which is the order the result tables are written
# in and differs from MODELS (the diagnostic tables' order). Kept explicit so a
# model added to MODELS does not silently reshuffle every published table; any
# model missing from here is appended after these, so nothing is dropped.
MARKDOWN_MODEL_ORDER = [
    "gemma-4-31b", "qwen-3-6-27b", "qwen-3-8-27b",
    "nemotron-3-nano-omni-30b-a3b-reasoning",
    "glm-5.3-flash", "muse-spark-1.3-contributor", "gemini-3.8-flash",
]


def _grid_models():
    return ([m for m in MARKDOWN_MODEL_ORDER if m in MODELS]
            + [m for m in MODELS if m not in MARKDOWN_MODEL_ORDER])


EXAM_LABELS = {
    "jee_advanced": "JEE Advanced",
    "oxford_tmua": "Oxford TMUA",
    "brazil_ime": "Brazil IME",
    "brazil_ita": "Brazil ITA",
    "cmi_entrance_msc_phd": "CMI MSc/PhD",
    "csir_net": "CSIR-NET",
}


# "MathTypes cumulative" row. For each (model, exam), the share of questions
# answered correctly at ANY correction pass -- the last point (k = 4) of each
# line in paper/ablations/correction_budget_cumulative.pdf. The cells come
# from ablations.correction_budget itself, so the numbers match the figure
# exactly. The denominator is fixed (every cell with a gradeable pass), so no
# pass is picked after seeing results. It is still an upper bound on
# MathTypes: a later pass can overwrite a right answer with a wrong one, and
# this counts the right one. So it is never the headline, and the bold "best
# in table" marker skips it.
CUMUL_LABEL = "MathTypes cumulative"
CUMUL_NOHEADER_LABEL = "MathTypes (dropped header) cumulative"
# Tags the dropped-header cumulative row reads: every exam's fixed tag, once.
NOHEADER_TAGS = sorted({t for tags in EXAM_TAGS_NOHEADER.values() for t in tags})

# MathTypes row -> (its cumulative row, the tags that cumulative row reads).
# A cumulative cell is only filled where its parent row's cell is reported, so
# a partial run never reappears through the per-pass data.
CUMUL_FOR = {
    "MathTypes": (CUMUL_LABEL, None),                # None = ablations.AUDITED_TAGS
    NOHEADER_LABEL: (CUMUL_NOHEADER_LABEL, NOHEADER_TAGS),
}
CUMUL_LABELS = [label for label, _tags in CUMUL_FOR.values()]


def _cumul_cells(tags=None):
    """(model, exam) -> [(uid, 0/1)] at the final pass: correct by any pass,
    graded exactly as the correction-budget figures are. `tags` defaults to the
    production tags (the "MathTypes cumulative" row)."""
    key = ("cumul", CLAIM_POLICY, tuple(tags) if tags else None)
    if key not in _CELL_CACHE:
        import ablations
        rows = ablations.load_mathtypes(tags or ablations.AUDITED_TAGS)
        if not rows:
            _CELL_CACHE[key] = {}
            return _CELL_CACHE[key]
        _, _, _, maxk, _, _, cumul_q = ablations.correction_budget(rows)
        _CELL_CACHE[key] = {(m, e): v for (m, e, k), v in cumul_q.items() if k == maxk}
    return _CELL_CACHE[key]


def cumulative_pooled(model, exams, B=20000, tags=None):
    """Pooled cumulative accuracy for one model over `exams`:
    {acc, se, exams, questions, cells}, or None. Shared by the markdown grid and
    plots/plot_token_pareto.py so both show the same number."""
    cc = _cumul_cells(tags)
    got = {e: cc[(model, e)] for e in exams if cc.get((model, e))}
    res = cluster_bootstrap(_pool(got), B=B) if got else None
    if not res:
        return None
    return {"acc": res[0], "se": res[5], "exams": len(got),
            "questions": res[3], "cells": res[4]}


def _grid_cell(cells, B, universe, modal_q):
    """One table cell: 'acc±1SE (n=, Q=)', or a dash."""
    if not cells:
        return "—", None
    nq = len({q for q, _ in cells})
    res = cluster_bootstrap(cells, B=B)
    if res is None:
        return "—", None
    point, lo, hi, nq, nc, se = res
    if universe and nq < MIN_QUESTION_COVERAGE * universe:
        return f"— (partial {nq}/{universe})", None
    runs = round(nc / nq) if nq else 0
    txt = f"{point*100:.1f}±{se*100:.1f}"
    notes = []
    if runs <= 1:
        notes.append("n=1")
    elif runs:
        notes.append(f"n={runs}")
    if modal_q and nq != modal_q:
        notes.append(f"Q={nq}")
    if notes:
        txt += " (" + ", ".join(notes) + ")"
    return txt, point


def print_markdown_exam(exam, B):
    got_all = {m: _sources(exam)[m]() for m in METHODS}
    models = _grid_models()
    universe = _universe(got_all)
    qs = [len({q for q, _ in c}) for by in got_all.values() for c in by.values() if c]
    modal_q = max(set(qs), key=qs.count) if qs else universe

    grid, points = {}, []
    for method in METHODS:
        for model in models:
            txt, pt = _grid_cell(got_all[method].get(model), B, universe, modal_q)
            grid[(method, model)] = txt
            if pt is not None:
                points.append(pt)
            # Only where the MathTypes cell itself is reported, so a partial
            # run does not reappear through the per-pass data.
            if method in CUMUL_FOR:
                clabel, ctags = CUMUL_FOR[method]
                cp = None if pt is None else cumulative_pooled(model, [exam], B, ctags)
                grid[(clabel, model)] = (
                    f"{cp['acc']*100:.1f}±{cp['se']*100:.1f} (Q={cp['questions']})"
                    if cp else "—")
    best = max(points, default=None)

    print(f"\n### {EXAM_LABELS.get(exam, exam)} — {universe} questions, ±1 SE\n")
    print("| Method | " + " | ".join(MODEL_LABELS.get(m, m) for m in models) + " |")
    print("|---|" + "---|" * len(models))
    for method in METHODS + CUMUL_LABELS:
        row = []
        for model in models:
            txt = grid.get((method, model), "—")
            if (method not in CUMUL_LABELS and best is not None
                    and txt.startswith(f"{best*100:.1f}±")):
                txt = f"**{txt}**"
            row.append(txt)
        label = f"**{method}**" if method == "MathTypes" else method
        if method in CUMUL_LABELS:
            label = f"_{method}_"
        print(f"| {label} | " + " | ".join(row) + " |")
    print(f"\n_{' / '.join(CUMUL_LABELS)}: share of questions answered correctly at ANY "
          "correction pass (correction_budget_cumulative.pdf, k=4). An upper bound "
          "on that MathTypes row, since a later pass can overwrite a right answer; not "
          "comparable to the other rows._")


def print_markdown_pooled(exams, B):
    per = {e: {m: _sources(e)[m]() for m in METHODS} for e in exams}
    models = _grid_models()
    univ = {e: _universe(per[e]) for e in exams}
    grid, points = {}, []
    for method in METHODS:
        for model in models:
            got = {}
            for e in exams:
                cells = per[e][method].get(model)
                if not cells:
                    continue
                nq = len({q for q, _ in cells})
                if univ[e] and nq < MIN_QUESTION_COVERAGE * univ[e]:
                    continue
                got[e] = cells
            if not got:
                grid[(method, model)] = "—"
                continue
            res = cluster_bootstrap(_pool(got), B=B)
            if res is None:
                grid[(method, model)] = "—"
                continue
            point, lo, hi, nq, nc, se = res
            # `exams` replaces Q here: pooling is only meaningful between rows
            # that cover the same exams, and a model run only on the exams it is
            # good at will otherwise look better than it is.
            grid[(method, model)] = f"{point*100:.1f}±{se*100:.1f} (exams={len(got)}, Q={nq})"
            points.append(point)
            if method in CUMUL_FOR:
                # Restricted to the exams the MathTypes cell covers.
                clabel, ctags = CUMUL_FOR[method]
                cp = cumulative_pooled(model, list(got), B, ctags)
                grid[(clabel, model)] = (
                    f"{cp['acc']*100:.1f}±{cp['se']*100:.1f} "
                    f"(exams={cp['exams']}, Q={cp['questions']})") if cp else "—"
    best = max(points, default=None)
    print(f"\n### POOLED across {len(exams)} exams — ±1 SE\n")
    print("| Method | " + " | ".join(MODEL_LABELS.get(m, m) for m in models) + " |")
    print("|---|" + "---|" * len(models))
    for method in METHODS + CUMUL_LABELS:
        row = []
        for model in models:
            txt = grid.get((method, model), "—")
            if (method not in CUMUL_LABELS and best is not None
                    and txt.startswith(f"{best*100:.1f}±")):
                txt = f"**{txt}**"
            row.append(txt)
        label = f"**{method}**" if method == "MathTypes" else method
        if method in CUMUL_LABELS:
            label = f"_{method}_"
        print(f"| {label} | " + " | ".join(row) + " |")
    print("\n_Rows covering different numbers of exams are not comparable. "
          "The cumulative rows are upper bounds (correct at any correction pass)._")


# ═══════════════════════════════════════════════════════════════════
# TOKEN COST (--metric tokens)
# ═══════════════════════════════════════════════════════════════════
# What a right answer costs, which accuracy alone cannot say. Every method here
# may spend up to 4 LLM calls per question -- the baselines through
# common.Session (cfg.max_calls), MathTypes through its correction loop
# (--max-corrections) -- so the comparison is like for like, and a method that
# buys accuracy by spending four times the tokens should have to show that.
#
# Both sides already record the PER-QUESTION total rather than one call's:
#   baselines / CoT : call.prompt_tokens / call.completion_tokens, which
#                     runner.py fills from Session.totals(), a sum over the
#                     whole trace.
#   MathTypes       : result.total_tokens, the sum of every pass's usage
#                     (verified against the per-pass usage blocks).
# So neither is undercounted for its extra calls, and nothing here needs to
# re-derive them.
#
# Cells whose API call failed are excluded: a transport error bills a partial
# question and would understate the cost of the ones that completed.

def _token_cells(exam: str) -> "dict[str, dict[str, list[dict]]]":
    key = ("tok", exam, CLAIM_POLICY)
    if key not in _CELL_CACHE:
        _CELL_CACHE[key] = _token_cells_uncached(exam)
    return _CELL_CACHE[key]


def _token_cells_uncached(exam: str) -> "dict[str, dict[str, list[dict]]]":
    """method -> model -> [{uid, ok, prompt, completion, total, calls}]."""
    out: "dict[str, dict[str, list]]" = {m: defaultdict(list) for m in METHODS}

    roots = {"CoT": COT_ROOT, "PoT": BL_ROOT / "pot", "PS": BL_ROOT / "ps",
             "PedCoT": BL_ROOT / "pedcot", "SelfCheck": BL_ROOT / "selfcheck",
             "SymCode": BL_ROOT / "symcode"}
    for method, root in roots.items():
        if not root.exists():
            continue
        for f in root.rglob("*.json"):
            if f.name in ("aggregate.json", "run_summary.json"):
                continue
            try:
                c = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            q = c.get("question") or {}
            if q.get("exam") != exam:
                continue
            uid = q.get("uid")
            if q.get("source") == "exam_eval" and TRUTH and uid not in TRUTH:
                continue
            call = c.get("call") or {}
            if not call.get("ok"):
                continue
            model = (c.get("_meta") or {}).get("model_slug")
            if not model:
                continue
            p, comp = call.get("prompt_tokens") or 0, call.get("completion_tokens") or 0
            ok = _baseline_ok(c)
            out[method][model].append(
                {"uid": uid, "ok": ok, "prompt": p, "completion": comp,
                 "total": p + comp, "calls": (c.get("method") or {}).get("calls_used") or 1})

    for label, tag_map in (("MathTypes", EXAM_TAGS), (NOHEADER_LABEL, EXAM_TAGS_NOHEADER)):
      tags = tag_map[exam]
      for tag in ([tags] if isinstance(tags, str) else tags):
        root = MT_ROOT / tag
        if not root.exists():
            continue
        for rp in root.rglob("result.json"):
            try:
                c = json.loads(rp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if (c.get("exam") or "jee_advanced") != exam or _is_api_error(c):
                continue
            uid = c.get("uid") or c.get("problem_id")
            if c.get("source") == "exam_eval" and TRUTH and uid not in TRUTH:
                continue
            passes = c.get("passes") or []
            p = sum((x.get("usage") or {}).get("prompt_tokens", 0) for x in passes)
            comp = sum((x.get("usage") or {}).get("completion_tokens", 0) for x in passes)
            total = c.get("total_tokens") or (p + comp)
            out[label][rp.parent.parent.parent.name].append(
                {"uid": uid, "ok": _cell_ok(c), "prompt": p, "completion": comp,
                 "total": total, "calls": len(passes) or 1})
    return out


def _token_rows(exams):
    """(method, model) -> pooled cell list across every exam in scope."""
    pooled: "dict[tuple, list]" = defaultdict(list)
    for e in exams:
        per = _token_cells(e)
        for method in METHODS:
            for model, cells in per[method].items():
                pooled[(method, model)].extend(cells)
    return pooled


def pooled_accuracy_rows(exams, B=20000):
    """(method, model) -> {acc, se, exams, questions, cells}, pooled.

    The data behind print_pooled_accuracy, returned instead of printed, so the
    Pareto plot puts the SAME number on its y-axis that the pooled table
    prints -- rather than recomputing accuracy a second way and quietly
    disagreeing with the tables it sits next to.
    """
    per = {e: {m: _sources(e)[m]() for m in METHODS} for e in exams}
    univ = {e: _universe(per[e]) for e in exams}
    out = {}
    for method in METHODS:
        for model in MODELS:
            got = {}
            for e in exams:
                cells = per[e][method].get(model)
                if not cells:
                    continue
                nq = len({q for q, _ in cells})
                if univ[e] and nq < MIN_QUESTION_COVERAGE * univ[e]:
                    continue
                got[e] = cells
            if not got:
                continue
            res = cluster_bootstrap(_pool(got), B=B)
            if res is None:
                continue
            point, lo, hi, nq, nc, se = res
            out[(method, model)] = {"acc": point, "se": se, "exams": len(got),
                                    "exam_list": list(got), "questions": nq, "cells": nc}
    return out


def print_tokens(exams, markdown=False, basis="total"):
    """Token cost on one basis.

    `basis` matters more than it looks. MathTypes' bill is almost entirely
    PROMPT -- 20k-50k tokens per question of registry documentation, re-sent on
    every correction pass -- while its COMPLETION tokens are lower than most
    baselines (Qwen3.8 emits 4.4k against PedCoT's 16.6k). Charging it for the
    prompt measures the harness's packaging; charging it for the completion
    measures how much the model actually had to write. Both are real costs and
    they point at different fixes, so neither is the default answer:
      total       what you pay the provider
      completion  how much reasoning the method actually required
      prompt      how much of the bill is the harness re-sending context
    """
    pooled = _token_rows(exams)
    models = _grid_models()
    label = {"total": "total", "completion": "completion", "prompt": "prompt"}[basis]
    basis_word = label  # `label` is reused for the row name below

    if markdown:
        print(f"\n### Token cost — mean {basis_word} tokens per question, pooled over "
              f"{len(exams)} exams\n")
        print("| Method | " + " | ".join(MODEL_LABELS.get(m, m) for m in models) + " |")
        print("|---|" + "---|" * len(models))
        for method in METHODS:
            row = []
            for model in models:
                cells = pooled.get((method, model)) or []
                if not cells:
                    row.append("—")
                    continue
                mean = sum(c[basis] for c in cells) / len(cells)
                calls = sum(c["calls"] for c in cells) / len(cells)
                row.append(f"{mean:,.0f} (calls {calls:.1f})")
            label = f"**{method}**" if method == "MathTypes" else method
            print(f"| {label} | " + " | ".join(row) + " |")

        print(f"\n### Token cost — {basis_word} tokens per CORRECT answer, pooled over "
              f"{len(exams)} exams\n")
        print("| Method | " + " | ".join(MODEL_LABELS.get(m, m) for m in models) + " |")
        print("|---|" + "---|" * len(models))
        for method in METHODS:
            row = []
            for model in models:
                cells = pooled.get((method, model)) or []
                ncorrect = sum(1 for c in cells if c["ok"])
                if not cells:
                    row.append("—")
                elif not ncorrect:
                    row.append("∞ (0 correct)")
                else:
                    row.append(f"{sum(c[basis] for c in cells) / ncorrect:,.0f}")
            label = f"**{method}**" if method == "MathTypes" else method
            print(f"| {label} | " + " | ".join(row) + " |")
        print("\n_Mean tokens per question, and total tokens spent divided by the number "
              "of correct answers. Both methods cap at 4 calls per question, "
              "so `calls` is how much of that budget each actually used._")
        return

    print("=" * 104)
    print(f"  TOKEN COST ({label}) -- pooled over {len(exams)} exam(s)")
    print("=" * 104)
    print(f"  {'method':10s} {'model':40s} {'cells':>6s} {'calls':>6s} "
          f"{'prompt':>9s} {'compl':>9s} {'tot/q':>9s} {'tot/correct':>12s} {'spent':>12s}")
    for method in METHODS:
        for model in models:
            cells = pooled.get((method, model)) or []
            if not cells:
                continue
            n = len(cells)
            spent = sum(c[basis] for c in cells)
            ncorrect = sum(1 for c in cells if c["ok"])
            per_correct = f"{spent / ncorrect:,.0f}" if ncorrect else "--"
            print(f"  {method:10s} {model:40s} {n:6d} "
                  f"{sum(c['calls'] for c in cells) / n:6.1f} "
                  f"{sum(c['prompt'] for c in cells) / n:9,.0f} "
                  f"{sum(c['completion'] for c in cells) / n:9,.0f} "
                  f"{spent / n:9,.0f} {per_correct:>12s} {spent:12,d}")
    print()


def print_pooled_failure(exams, B, mode):
    cache = {e: (_failure_cells(e, False), _failure_cells(e, True)) for e in exams}
    print("=" * 104)
    print("  POOLED ACROSS EXAMS -- failure modes (MathTypes typed pipeline)")
    print("=" * 104)
    print(_FAIL_LEGEND)
    print(_POOL_LEGEND)
    print(f"  {'model':40s} {'unfam':>7s} {spread_head(mode)} {'strict':>7s} "
          f"{'formal':>7s} {'informl':>7s} {'noclaim':>7s} {'nocomp':>7s} "
          f"{'1stpass':>8s} {'exams':>6s} {'cells':>6s} {'apierr':>7s}")
    for model in MODELS:
        got, first_got, dropped = {}, {}, 0
        for e in exams:
            (cells, drop), (fcells, _) = cache[e]
            c = cells.get(model)
            if not c:
                continue
            u = _universe({"x": {m: [(q, True) for q, _ in v]
                                 for m, v in cells.items()}})
            if u and len({q for q, _ in c}) < MIN_QUESTION_COVERAGE * u:
                continue
            got[e] = c
            first_got[e] = fcells.get(model) or []
            dropped += drop.get(model, 0)
        if not got:
            continue
        pooled = _pool(got)
        n = len(pooled)
        counts = Counter(b for _, b in pooled)
        res = cluster_bootstrap([(q, b in _no_result_set()) for q, b in pooled], B=B)
        if res is None:
            continue
        point, lo, hi, nq, nc, se = res
        strict = sum(1 for _, b in pooled if b != "formal") / n
        fp_pool = _pool(first_got)
        fp_s = "     --"
        if fp_pool:
            bad = sum(1 for _, b in fp_pool if b != "formal")
            fp_s = f"{bad / len(fp_pool) * 100:6.1f}%"
        print(f"  {model:40s} {point*100:6.1f}% "
              f"{spread_cols(point, lo, hi, se, mode)} {strict*100:6.1f}% "
              f"{counts['formal']/n*100:6.1f}% {counts['informal_only']/n*100:6.1f}% "
              f"{counts['no_claim']/n*100:6.1f}% {counts['compile_error']/n*100:6.1f}% "
              f"{fp_s:>8s} {len(got):6d} {n:6d} {dropped:7d}")
    print()


EPILOG = """examples:
  python compute_intervals.py                           accuracy, per exam + pooled
  python compute_intervals.py --no-pooled               per-exam tables only
  python compute_intervals.py --metric failure          unfamiliar-problem rate
  python compute_intervals.py --metric both             everything
  python compute_intervals.py --interval se             only the SE column
  python compute_intervals.py --exam brazil_ita         one exam
  python compute_intervals.py --only-pooled --metric both
"""


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Hard-subset result tables: accuracy and failure modes.",
        epilog=EPILOG)
    ap.add_argument("--exam", default=None, choices=EXAMS,
                    help="restrict to one exam (default: all)")
    ap.add_argument("--metric", default="accuracy",
                    choices=["accuracy", "failure", "both", "tokens"],
                    help="accuracy table, failure-mode table, or both")
    ap.add_argument("--interval", default="both",
                    choices=["both", "ci95", "se"],
                    help="which spread columns to print: 'both' (default) shows "
                         "the 95%% CI half-width and 1 standard error side by "
                         "side; 'ci95' or 'se' shows just that one.")
    ap.add_argument("--pooled", action="store_true",
                    help="(default now; accepted for compatibility)")
    ap.add_argument("--no-pooled", action="store_true",
                    help="suppress the pooled-across-exams section at the end")
    ap.add_argument("--only-pooled", action="store_true",
                    help="print ONLY the pooled section, no per-exam tables")
    ap.add_argument("--markdown", action="store_true",
                    help="print the method x model result tables as markdown -- every exam "
                         "plus a pooled table -- instead of the long diagnostic tables. "
                         "Always 1 SE. Each cell carries n= (runs) and Q= (questions "
                         "reached, shown when it differs from the exam's modal coverage).")
    ap.add_argument("--token-basis", default="total",
                    choices=["total", "completion", "prompt"],
                    help="which tokens --metric tokens charges for. 'total' is the bill; "
                         "'completion' is how much reasoning the method actually required, "
                         "which is the fairer comparison when one method's cost is mostly "
                         "re-sent prompt (MathTypes' is); 'prompt' isolates that overhead.")
    ap.add_argument("--bootstrap", type=int, default=20000)
    ap.add_argument("--claim-policy", default="any",
                    choices=["any", "unformalizable", "formal"],
                    help="which questions may have their final answer carried by "
                         "an UNVERIFIED informal_step. 'any' (default): all. "
                         "'unformalizable': only questions whose key is a yes/no "
                         "verdict no step type can express. 'formal': none.")
    args = ap.parse_args()
    global ALLOW_UNVERIFIED, CLAIM_POLICY, UNFORMALIZABLE
    CLAIM_POLICY = args.claim_policy
    UNFORMALIZABLE = _unformalizable_uids()
    ALLOW_UNVERIFIED = (CLAIM_POLICY != "formal")
    hm.DEFAULT_ALLOW_UNVERIFIED = ALLOW_UNVERIFIED
    note = {"any": " -- UNVERIFIED informal_step claims COUNTED on every question",
            "unformalizable": f" -- prose claims allowed only on the "
                              f"{len(UNFORMALIZABLE)} verdict-keyed questions",
            "formal": ""}[CLAIM_POLICY]
    print(f"  [claim-policy: {args.claim_policy}{note}]")
    print()

    exams = [args.exam] if args.exam else EXAMS
    mode = args.interval

    if args.metric == "tokens":
        print_tokens(exams, markdown=args.markdown, basis=args.token_basis)
        return

    if args.markdown:
        if not args.only_pooled:
            for exam in exams:
                print_markdown_exam(exam, args.bootstrap)
        if (args.only_pooled or not args.no_pooled) and len(exams) > 1:
            print_markdown_pooled(exams, args.bootstrap)
            print_tokens(exams, markdown=True, basis="total")
            print_tokens(exams, markdown=True, basis="completion")
        return

    if not args.only_pooled:
        for exam in exams:
            if args.metric in ("accuracy", "both"):
                print_accuracy(exam, args.bootstrap, mode)
            if args.metric in ("failure", "both"):
                print_failure(exam, args.bootstrap, mode)

    # The pooled section is the default tail of every run. It is skipped only
    # when suppressed, or when there is nothing to pool: pooling a single exam
    # just reprints that exam's table under a misleading heading.
    if args.only_pooled or (not args.no_pooled and len(exams) > 1):
        if args.metric in ("accuracy", "both"):
            print_pooled_accuracy(exams, args.bootstrap, mode)
        if args.metric in ("failure", "both"):
            print_pooled_failure(exams, args.bootstrap, mode)
    elif not args.no_pooled and len(exams) == 1:
        print("  [pooled section skipped: --exam selects a single exam]")


if __name__ == "__main__":
    main()
