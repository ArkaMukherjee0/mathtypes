"""MathTypes ablation tables + correction-budget figures.

Three ablations that the results already on disk can support:

  A. CORRECTION BUDGET   accuracy / coverage as a function of correction passes.
                         Two readings, both reported: PER-PASS (what share of
                         the attempts made at pass k were right -- carries a
                         selection effect, since a problem that converges leaves
                         the loop) and CUMULATIVE (of ALL problems, what share
                         had produced a correct answer by pass <= k -- fixed
                         denominator, monotone, no selection effect). The
                         cumulative curve is the one that answers "what is the
                         loop buying us"; it is an upper bound on the final
                         graded score, since a later pass can overwrite a
                         correct answer with a wrong one.

  B. REGISTRY GENERATION pre-audit shared registry (mt-hardset-pp) vs post-audit
                         per-exam registries (mt-audited-*), restricted to the
                         uid x model intersection so the comparison is paired.
                         CONFOUNDED: the audit and the per-exam split landed
                         together, so this measures their joint effect. Stated,
                         not hidden.

  C. FORMALIZATION TAX   MathTypes graded accuracy minus direct-inference
                         graded accuracy, same rows, same comparators.

EVERY accuracy here is `graded` -- the model's extracted answer against the
official key through exam_eval.scoring. The runner's own `final_verdict` /
assay_final_confidence is NOT used and must not be: for MCQ-Single/Matching
rows it only checks that the claimed value is consistent with the option the
program selected (self-consistency, not correctness), which is why it reads as
high as 0.95 on row sets whose graded accuracy is 0.17.

(`assay_final_confidence` / `assay_sp_confidence` were called `final_accuracy`
/ `single_pass_accuracy`. Same numbers, same meaning -- renamed because the old
names read as correctness and this file's whole warning is that they are not.
Both spellings are still written to aggregate.json.)

    python ablations.py --table            # all three tables, text + csv
    python ablations.py --figures          # correction-budget line graphs
    python ablations.py --table --figures
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
MT_ROOT = HERE / "results_hardset_mathtypes"
DIRECT_ROOT = REPO / "mathtypes_v0.2.0" / "exam_eval" / "results_hardset" / "hardset-v1"
OUT = REPO / "paper" / "ablations"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "mathtypes_v0.2.0"))

# Derived from the runner's own per-exam tag map rather than restated here.
# The restated version went stale: it still named `mt-audited-cmi-ime-ita`, the
# pre-split shared tag that now holds 62 cells, while the six current per-exam
# tags -- carrying 3,628 cells between them, including the CSIR-NET run this
# file's README still describes as missing -- were not read at all. A list that
# has to be edited whenever a tag changes will go stale again; this one cannot.
import hardset_mathtypes_runner as _hm  # noqa: E402

AUDITED_TAGS = [_hm.DEFAULT_RUN_TAG_FOR_EXAM[e] for e in _hm.DEFAULT_RUN_TAG_FOR_EXAM]
PREAUDIT_TAG = "mt-hardset-pp"

# Registry-size ablation (eval/jee-adv-evals/build_subset_registries.py). One
# tag per rung; absent until that rung has been run.
SIZE_LADDER_TAGS = ["mt-size-jee-r04", "mt-size-jee-r09", "mt-size-jee-r19",
                    "mt-size-jee-r33", "mt-size-jee-r56", "mt-size-jee-r99"]
SIZE_LADDER_N = {"mt-size-jee-r04": 4, "mt-size-jee-r09": 9, "mt-size-jee-r19": 19,
                 "mt-size-jee-r33": 33, "mt-size-jee-r56": 56, "mt-size-jee-r99": 99}
SIZE_LADDER_LABEL = {"mt-size-jee-r04": "4T/0Th", "mt-size-jee-r09": "7T/2Th",
                     "mt-size-jee-r19": "10T/9Th", "mt-size-jee-r33": "14T/19Th (S0)",
                     "mt-size-jee-r56": "18T/38Th", "mt-size-jee-r99": "24T/75Th (full)"}

# Audit-effectiveness ablation (mathtypes_v0.2.0/registries/ablation_audit/).
# JEE Advanced only, because that is the one exam for which pre- and post-audit
# used the same registry FILE, so the per-exam split is not a confound.
#
# Each label maps to a LIST of run tags, not one, because "pre-audit" data
# exists under two tags that were never meant to be the same experiment:
# `mt-hardset-pp` is the original 2026-09-01 run (gemma-4-31b, nemotron,
# qwen-3-6-27b, qwen-3-8-27b -- the four models judged_against at the time)
# and `mt-audit-jee-preaudit` is the 2026-09-20 backfill of the SAME registry
# for glm-5.3-flash and muse-spark-1.3 (the two best JEE models, added after
# the fact so this comparison covers them too). No model appears in both, so
# merging is additive, not a double-count.
AUDIT_ARM_TAGS = {
    "pre-audit (37T/48Th, 52 eval-sourced)": ["mt-hardset-pp", "mt-audit-jee-preaudit"],
    "pre-consolidation (22T/93Th, clean)": ["mt-audit-jee-preconsolidation"],
    "shipped (24T/75Th)": ["mt-audited-jee-22T75Th"],
}

EXAM_ORDER = ["jee_advanced", "brazil_ime", "brazil_ita", "cmi_entrance_msc_phd", "csir_net", "oxford_tmua"]
EXAM_LABEL = {
    "jee_advanced": "JEE Advanced", "brazil_ime": "Brazilian IME",
    "brazil_ita": "Brazilian ITA", "cmi_entrance_msc_phd": "CMI MSc/PhD",
    "csir_net": "CSIR-NET", "oxford_tmua": "Oxford TMUA",
}
MODEL_LABEL = {
    "gemma-4-31b": "gemma-4-31b", "qwen-3-6-27b": "qwen-3-6-27b",
    "qwen-3-8-27b": "qwen-3-8-27b",
    "nemotron-3-nano-omni-30b-a3b-reasoning": "nemotron-reasoning",
    "muse-spark-1.3-contributor": "muse-spark-1.3", "glm-5.3-flash": "glm-5.3-flash",
    "union-alpha": "union-alpha", "gemini-3.8-flash": "gemini-3.8-flash",
}
MODEL_COLOR = {
    "gemma-4-31b": "#2a78d6", "qwen-3-6-27b": "#eb6834", "qwen-3-8-27b": "#1baf7a",
    "nemotron-3-nano-omni-30b-a3b-reasoning": "#8c5ad6", "muse-spark-1.3-contributor": "#d6a32a",
    "glm-5.3-flash": "#c2447a", "union-alpha": "#5a8c8c", "gemini-3.8-flash": "#5a8c8c",
}
# Left out of the correction-budget figures (still in the tables and csv):
# union-alpha only ever ran JEE Advanced, so it is a single stray line.
FIGURE_EXCLUDE = {"union-alpha"}


# ---------------------------------------------------------------- loading
def _iter_cells(root, tag):
    base = root / tag
    if not base.is_dir():
        return
    for model_dir in sorted(base.iterdir()):
        if not model_dir.is_dir():
            continue
        for run_dir in sorted(model_dir.iterdir()):
            if not run_dir.is_dir() or not run_dir.name.startswith("run_"):
                continue
            for prob_dir in run_dir.iterdir():
                rp = prob_dir / "result.json"
                if not rp.is_file():
                    continue
                try:
                    yield model_dir.name, run_dir.name, json.loads(rp.read_text(encoding="utf-8"))
                except Exception:
                    continue


def load_mathtypes(tags):
    # `_cell_ok` re-derives each cell's verdict from its stored verification
    # report against the CURRENT manifest, the same regrade compute_intervals'
    # tables use (--claim-policy any). The stored `graded.is_correct` is only
    # as good as the extractor and answer key at write time -- for JEE that
    # predates the MCQ-Single/Multiple fix -- so every table fed by this
    # loader (registry-generation, formalization tax, the size ladder, the
    # audit arms) now reads the same regraded numbers ablation_tables.txt is
    # cited against, instead of stale pre-regrade ones.
    from compute_intervals import _cell_ok
    rows = []
    for tag in tags:
        for model, run, d in _iter_cells(MT_ROOT, tag):
            g = d.get("graded") or {}
            if "is_correct" not in g:
                continue
            rows.append({
                "tag": tag, "model": model, "run": run,
                "exam": d.get("exam") or d.get("source"), "uid": d.get("uid"),
                "correct": _cell_ok(d), "record": d,
            })
    return rows


def load_direct():
    # Graded under strict formatting, the same rule compute_intervals applies
    # to every baseline, not the stored verdict (cells were written under
    # different scorers).
    from compute_intervals import _baseline_ok
    rows = []
    if not DIRECT_ROOT.is_dir():
        return rows
    for model_dir in sorted(DIRECT_ROOT.iterdir()):
        if not model_dir.is_dir():
            continue
        for run_dir in sorted(model_dir.iterdir()):
            if not run_dir.is_dir() or not run_dir.name.startswith("run_"):
                continue
            for f in run_dir.rglob("*.json"):
                if f.name.startswith("aggregate"):
                    continue
                try:
                    d = json.loads(f.read_text(encoding="utf-8"))
                except Exception:
                    continue
                q = d.get("question") or {}
                s = d.get("scoring") or {}
                if "is_correct" not in s:
                    continue
                rows.append({"model": model_dir.name, "run": run_dir.name,
                             "exam": q.get("exam") or q.get("source"),
                             "uid": q.get("uid"), "correct": _baseline_ok(d)})
    return rows


def _mean(vals):
    return sum(vals) / len(vals) if vals else None


def _fmt(v):
    return "  -  " if v is None else "{:5.1f}".format(100 * v)


def _signed(v):
    return "   -   " if v is None else "{:+.1f}".format(100 * v)


# ---------------------------------------------------- A. correction budget
def correction_budget(rows):
    import hardset_mathtypes_runner as hmr

    uid_map = {}
    for p in hmr.load_jee_advanced_problems():
        uid_map[p["uid"]] = p
    ee, _ = hmr.load_exam_eval_problems()
    for p in ee:
        uid_map[p["uid"]] = p
    # Same override as compute_intervals._qtype_fmt: on JEE rows (no
    # answer_format) the manifest's question_type wins over the JEE source
    # CSVs, which label six 2023 P1 multi-select questions MCQ-Single.
    import csv
    manifest_qt = {}
    if hmr.MANIFEST.exists():
        for r in csv.DictReader(open(hmr.MANIFEST, encoding="utf-8")):
            if not (r.get("answer_format") or "").strip() and r.get("question_type") in hmr.QTYPE_TO_FORMAT:
                manifest_qt[r["uid"]] = r["question_type"]

    def grade_pass(pobj, problem):
        report = pobj.get("report_data")
        if not report:
            return None
        qt = manifest_qt.get(problem.get("uid"), problem.get("question_type", "MCQ-Single"))
        claimed = hmr.extract_claimed_answer_text(report, qt)
        if not claimed:
            return None
        fmt = problem.get("answer_format") or hmr.QTYPE_TO_FORMAT.get(qt, "")
        # score_claim, not a bare score_response: it is the call the final
        # verdict (compute_intervals._cell_ok) goes through, and it maps a
        # letter claim onto a digit-labelled key (CSIR-NET). Without it every
        # letter-answered CSIR pass scored wrong -- qwen-3-6-27b's CSIR
        # cumulative read 19% against a 65% final answer.
        sc = hmr.score_claim(claimed, problem.get("answer", ""), fmt)
        return bool(sc.get("is_correct"))

    per_pass, cumul, cov = defaultdict(list), defaultdict(list), defaultdict(list)
    # Same outcomes as cumul, keyed by uid so a caller can cluster-bootstrap
    # them (compute_intervals.py --markdown's "MathTypes cumulative" row).
    cumul_q = defaultdict(list)
    maxk, ungradeable, unmatched = 1, 0, 0

    graded_rows = []
    for r in rows:
        problem = uid_map.get(r["uid"])
        if problem is None or r["exam"] is None:
            unmatched += 1
            continue
        outcomes, any_g = {}, False
        for p in r["record"].get("passes", []):
            k = p.get("pass_number")
            if not isinstance(k, int):
                continue
            maxk = max(maxk, k)
            if isinstance(p.get("coverage"), (int, float)):
                cov[(r["model"], r["exam"], k)].append(p["coverage"])
            res = grade_pass(p, problem)
            if res is None:
                continue
            any_g = True
            outcomes[k] = res
            per_pass[(r["model"], r["exam"], k)].append(1 if res else 0)
        if not any_g:
            ungradeable += 1
            continue
        graded_rows.append((r["model"], r["exam"], r["uid"], outcomes))

    for model, exam, uid, outcomes in graded_rows:
        best = False
        for k in range(1, maxk + 1):
            best = best or outcomes.get(k, False)
            cumul[(model, exam, k)].append(1 if best else 0)
            cumul_q[(model, exam, k)].append((uid, 1 if best else 0))

    return per_pass, cumul, cov, maxk, ungradeable, unmatched, cumul_q


# ------------------------------------------------------------- reporting
def agg_by(rows, keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(1 if r["correct"] else 0)
    return out


def _exam_rank(e):
    return EXAM_ORDER.index(e) if e in EXAM_ORDER else 9


def table_correction_budget(per_pass, cumul, cov, maxk, f):
    f.write("\n=== A. Correction budget (graded independently at each pass) ===\n")
    f.write("    cum@k  = of ALL problems, share correct by pass <= k  (fixed denominator)\n")
    f.write("    pp@k   = of attempts made AT pass k, share correct    (selection effect)\n")
    f.write("    cov@k  = mean step coverage at pass k\n")
    for model in sorted({k[0] for k in cumul}):
        f.write("\n  " + MODEL_LABEL.get(model, model) + "\n")
        hdr = "    " + "{:14s}".format("exam")
        hdr += "".join("{:>8s}".format("cum@" + str(k)) for k in range(1, maxk + 1)) + "  |"
        hdr += "".join("{:>8s}".format("pp@" + str(k)) for k in range(1, maxk + 1)) + "  |"
        hdr += "".join("{:>8s}".format("cov@" + str(k)) for k in range(1, maxk + 1))
        f.write(hdr + "\n")
        for exam in EXAM_ORDER:
            if not any((model, exam, k) in cumul for k in range(1, maxk + 1)):
                continue
            c = "".join("{:>8s}".format(_fmt(_mean(cumul.get((model, exam, k), [])))) for k in range(1, maxk + 1))
            p = "".join("{:>8s}".format(_fmt(_mean(per_pass.get((model, exam, k), [])))) for k in range(1, maxk + 1))
            v = "".join("{:>8s}".format(_fmt(_mean(cov.get((model, exam, k), [])))) for k in range(1, maxk + 1))
            n = len(cumul.get((model, exam, 1), []))
            f.write("    {:14s}{}  |{}  |{}   n={}\n".format(EXAM_LABEL.get(exam, exam), c, p, v, n))


def table_registry_generation(pre_rows, post_rows, f):
    pre_keys = {(r["model"], r["uid"]) for r in pre_rows}
    post_keys = {(r["model"], r["uid"]) for r in post_rows}
    shared = pre_keys & post_keys
    pre_s = [r for r in pre_rows if (r["model"], r["uid"]) in shared]
    post_s = [r for r in post_rows if (r["model"], r["uid"]) in shared]
    pre, post = agg_by(pre_s, ["model", "exam"]), agg_by(post_s, ["model", "exam"])
    f.write("\n\n=== B. Registry generation: pre-audit shared vs post-audit per-exam ===\n")
    f.write("    CONFOUNDED: the audit and the per-exam split landed together, so this\n")
    f.write("    measures their JOINT effect. Paired on (model, uid); only cells present\n")
    f.write("    in both generations are counted.\n")
    f.write("{:22s} {:14s} {:>6s} {:>6s} {:>6s} {:>6s} {:>8s}\n".format(
        "model", "exam", "n_pre", "pre%", "n_post", "post%", "delta"))
    for key in sorted(set(pre) & set(post), key=lambda t: (t[0], _exam_rank(t[1]))):
        a, b = _mean(pre[key]), _mean(post[key])
        d = (b - a) if (a is not None and b is not None) else None
        f.write("{:22s} {:14s} {:>6d} {:>6s} {:>6d} {:>6s} {:>8s}\n".format(
            MODEL_LABEL.get(key[0], key[0]), EXAM_LABEL.get(key[1], key[1]),
            len(pre[key]), _fmt(a), len(post[key]), _fmt(b), _signed(d)))
    f.write("  shared (model,uid) pairs: {}\n".format(len(shared)))


def table_formalization_tax(mt_rows, direct_rows, f):
    mt = agg_by(mt_rows, ["model", "exam"])
    di = agg_by(direct_rows, ["model", "exam"])
    f.write("\n\n=== C. Formalization tax: MathTypes(graded) - direct(graded), post-audit ===\n")
    f.write("    NOTE: n_mt and n_di differ (different run counts and row sets).\n")
    f.write("    Unify before this becomes a paper table -- see methods.md 6.4.\n")
    f.write("{:22s} {:14s} {:>5s} {:>6s} {:>5s} {:>6s} {:>8s}\n".format(
        "model", "exam", "n_mt", "MT%", "n_di", "DI%", "tax"))
    for key in sorted(mt, key=lambda t: (t[0], _exam_rank(t[1]))):
        a, b = _mean(mt[key]), _mean(di.get(key, []))
        tax = (a - b) if (a is not None and b is not None) else None
        f.write("{:22s} {:14s} {:>5d} {:>6s} {:>5d} {:>6s} {:>8s}\n".format(
            MODEL_LABEL.get(key[0], key[0]), EXAM_LABEL.get(key[1], key[1]),
            len(mt[key]), _fmt(a), len(di.get(key, [])), _fmt(b), _signed(tax)))
    f.write("\n  Pooled, each model restricted to the exams IT has post-audit runs for:\n")
    mt_m = agg_by(mt_rows, ["model"])
    for key in sorted(mt_m):
        model = key[0]
        own_exams = {r["exam"] for r in mt_rows if r["model"] == model}
        di_own = [1 if r["correct"] else 0 for r in direct_rows
                  if r["model"] == model and r["exam"] in own_exams]
        a, b = _mean(mt_m[key]), _mean(di_own)
        tax = (a - b) if (a is not None and b is not None) else None
        f.write("  {:22s} MT {:>6s} (n={:4d})   DI {:>6s} (n={:4d})   tax {:>8s}   [{} exam(s)]\n".format(
            MODEL_LABEL.get(model, model), _fmt(a), len(mt_m[key]),
            _fmt(b), len(di_own), _signed(tax), len(own_exams)))


def _coverage_of(record):
    """Mean coverage across the passes of one cell, or None."""
    vals = []
    for ps in record.get("passes", []):
        rep = ps.get("report_data") or {}
        if isinstance(rep.get("coverage"), (int, float)):
            vals.append(rep["coverage"])
    return _mean(vals)


def _prompt_tokens_of(record):
    first = (record.get("passes") or [{}])[0]
    return ((first.get("usage") or {}).get("prompt_tokens")) or None


def _any_claim_correct(record):
    """(correct, answer_came_from_an_unverified_step) under the size-ladder rule.

    The production grader reads a Numerical answer only from a PASSing
    evaluate_expression / solve_linear / solve_polynomial /
    evaluate_integral_equation step (jee_eval_runner._extract_numeric_result).
    r04 has none of those types and r09 only solve_linear, so on the 26
    Numerical JEE rows the bottom rungs score zero by construction -- a drop
    the grader makes, not the vocabulary. This rule keeps the production
    answer where one exists and otherwise takes the last claim of an
    answer-bearing escape hatch (informal_step / translate_to_formal), which
    is how Expression rows are already graded. Applied to every rung alike.
    """
    # stored/qtype/fmt/answer all come from the manifest via compute_intervals,
    # the same regrade `"correct"` uses elsewhere in this file -- not the
    # record's own write-time snapshot, which for JEE predates the
    # MCQ-Single/Multiple fix.
    from compute_intervals import _cell_ok, _qtype_fmt
    stored = _cell_ok(record)
    qtype, fmt, answer = _qtype_fmt(record)
    passes = record.get("passes") or []
    report = (passes[-1].get("report_data") if passes else None) or {}
    steps = report.get("step_results") or []
    if not steps or _hm.extract_claimed_answer_text(report, qtype) is not None:
        return stored, False
    if qtype != "Numerical":
        return stored, False
    for s in reversed(steps):
        if s.get("type") in _hm.ANSWER_BEARING_UNVERIFIED and s.get("claimed_result"):
            g = _hm.score_claim(str(s["claimed_result"]), answer, fmt)
            return bool(g.get("is_correct")), True
    return stored, False


def table_registry_size(rows, f):
    """D. Registry size sensitivity -- the log ladder, JEE Advanced only.

    Reported alongside prompt tokens on purpose: registry size is a vocabulary
    AND a prompt-length tax, the two move together by construction, and a
    reader who is not shown the second will read the whole curve as the first.

    Two accuracies: `acc%` is the production grader; `any%` also accepts a
    Numerical answer carried by an unverified escape-hatch step (see
    _any_claim_correct), and `unv%` is the share of cells whose answer came
    from one. Read the curve off `any%`; `acc%` is shown so the gap is visible.
    """
    f.write("\n\n=== D. Registry size sensitivity (JEE Advanced) ===\n")
    present = [t for t in SIZE_LADDER_TAGS if any(r["tag"] == t for r in rows)]
    if not present:
        f.write("    NOT RUN. Build the ladder with build_subset_registries.py, then run\n")
        f.write("    one arm per rung -- see paper/ablations/PLAN.md for the CLIs.\n")
        return
    missing = [t for t in SIZE_LADDER_TAGS if t not in present]
    if missing:
        f.write("    PARTIAL -- not yet run: {}\n".format(", ".join(missing)))
    f.write("    Each rung is a prefix of the shipped registry in arrival order, so the\n")
    f.write("    vocabularies are nested and the x-axis is one knob.\n")
    f.write("{:22s} {:16s} {:>5s} {:>7s} {:>7s} {:>7s} {:>6s} {:>8s} {:>10s}\n".format(
        "model", "registry", "N", "n", "acc%", "any%", "unv%", "cover", "prompt_tok"))
    for model in sorted({r["model"] for r in rows if r["tag"] in present}):
        for tag in present:
            cells = [r for r in rows if r["tag"] == tag and r["model"] == model]
            if not cells:
                continue
            acc = _mean([1 if c["correct"] else 0 for c in cells])
            lenient = [_any_claim_correct(c["record"]) for c in cells]
            acc_any = _mean([1 if ok else 0 for ok, _u in lenient])
            unv = _mean([1 if u else 0 for _ok, u in lenient])
            cov = _mean([v for v in (_coverage_of(c["record"]) for c in cells) if v is not None])
            tok = _mean([v for v in (_prompt_tokens_of(c["record"]) for c in cells) if v])
            f.write("{:22s} {:16s} {:>5d} {:>7d} {:>7s} {:>7s} {:>6s} {:>8s} {:>10s}\n".format(
                MODEL_LABEL.get(model, model), SIZE_LADDER_LABEL.get(tag, tag),
                SIZE_LADDER_N.get(tag, 0), len(cells), _fmt(acc), _fmt(acc_any), _fmt(unv),
                "  -  " if cov is None else "{:5.3f}".format(cov),
                "   -  " if tok is None else "{:6.0f}".format(tok)))


def table_audit_arms(rows, f):
    """E. Audit effectiveness, JEE Advanced only, paired on (model, uid).

    Three arms rather than two. The two-arm version moves three variables at
    once on the other five exams -- the audit, the per-exam registry split, and
    the removal of 52 eval-sourced entries. Restricting to JEE removes the
    split, because JEE used registry.json in both generations. The middle arm
    removes the contamination difference, because it is already post-quarantine.
    """
    f.write("\n\n=== E. Audit effectiveness (JEE Advanced, paired) ===\n")
    per_arm = {}
    for label, tags in AUDIT_ARM_TAGS.items():
        cells = [r for r in rows if r["tag"] in tags and r["exam"] == "jee_advanced"]
        if cells:
            per_arm[label] = cells
    if len(per_arm) < 2:
        f.write("    NOT RUNNABLE YET -- arms present: {}\n".format(
            ", ".join(per_arm) or "none"))
        f.write("    See paper/ablations/PLAN.md for the CLIs.\n")
        return

    shared = set.intersection(*[{(c["model"], c["uid"]) for c in cells}
                                for cells in per_arm.values()])
    f.write("    Paired on {} (model, uid) pairs present in every arm.\n".format(len(shared)))
    f.write("    The pre-audit arm's registry carried 52 entries sourced from EVALUATION\n")
    f.write("    problems, so pre->shipped mixes decontamination with the audit; that\n")
    f.write("    advantage was the pre-audit arm's, which makes a positive audit effect\n")
    f.write("    measured this way a lower bound. pre-consolidation->shipped is clean of it.\n")
    f.write("{:22s} {:40s} {:>6s} {:>7s}\n".format("model", "arm", "n", "acc%"))
    for model in sorted({m for m, _u in shared}):
        base = None
        for label, cells in per_arm.items():
            sel = [c for c in cells if (c["model"], c["uid"]) in shared and c["model"] == model]
            if not sel:
                continue
            acc = _mean([1 if c["correct"] else 0 for c in sel])
            delta = "" if base is None else "   {}".format(_signed(acc - base))
            if base is None:
                base = acc
            f.write("{:22s} {:40s} {:>6d} {:>7s}{}\n".format(
                MODEL_LABEL.get(model, model), label, len(sel), _fmt(acc), delta))


def write_csv(per_pass, cumul, cov, maxk):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "correction_budget.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "exam", "pass", "n_cumulative", "cumulative_acc",
                    "n_per_pass", "per_pass_acc", "n_cov", "mean_coverage"])
        for key in sorted(set(cumul) | set(per_pass) | set(cov)):
            model, exam, k = key
            w.writerow([model, exam, k,
                        len(cumul.get(key, [])), _mean(cumul.get(key, [])),
                        len(per_pass.get(key, [])), _mean(per_pass.get(key, [])),
                        len(cov.get(key, [])), _mean(cov.get(key, []))])


# ------------------------------------------------------ vocab-ladder figures
def _vocab_ladder_series(rows):
    """(model, tag) -> {acc, acc_any, cov, prompt_tok}, the same per-cell
    stats table_registry_size prints, keyed for plotting. Only tags/models
    with cells present are included."""
    from collections import defaultdict as _dd
    by_model_tag = _dd(list)
    for r in rows:
        by_model_tag[(r["model"], r["tag"])].append(r)
    out = {}
    for (model, tag), cells in by_model_tag.items():
        lenient = [_any_claim_correct(c["record"]) for c in cells]
        cov = _mean([v for v in (_coverage_of(c["record"]) for c in cells) if v is not None])
        tok = _mean([v for v in (_prompt_tokens_of(c["record"]) for c in cells) if v])
        out[(model, tag)] = {
            "n": len(cells),
            "acc": _mean([1 if c["correct"] else 0 for c in cells]),
            "acc_any": _mean([1 if ok else 0 for ok, _u in lenient]),
            "cov": cov, "prompt_tok": tok,
        }
    return out


def vocab_ladder_figures(size_rows):
    """One line graph for the registry-size ladder (JEE Advanced, Table D),
    three panels side by side -- accuracy, step coverage, prompt cost --
    styled to match figures()/correction_budget_*.pdf: same model palette,
    same spine/grid/legend treatment, same dpi and output pair. Registry
    size N is the x-axis instead of pass k, since there is no exam axis to
    grid over here (JEE Advanced only)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    present_tags = [t for t in SIZE_LADDER_TAGS if any(r["tag"] == t for r in size_rows)]
    if not present_tags:
        print("vocab-ladder figures: no rungs on disk, skipping")
        return
    models = sorted({r["model"] for r in size_rows if r["tag"] in present_tags} - FIGURE_EXCLUDE)
    series = _vocab_ladder_series([r for r in size_rows if r["tag"] in present_tags])
    xs = [SIZE_LADDER_N[t] for t in present_tags]
    xticklabels = [SIZE_LADDER_LABEL.get(t, t) for t in present_tags]

    # (ylabel, metric key, ylim) -- one panel per entry, left to right.
    panels = [
        ("accuracy (acc%)", "acc", (-0.03, 1.03)),
        ("mean step coverage", "cov", (-0.03, 1.03)),
        ("prompt tokens (first pass)", "prompt_tok", None),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6))
    for ax, (ylab, key, ylim) in zip(axes, panels):
        for model in models:
            color = MODEL_COLOR.get(model, "#888888")
            label = MODEL_LABEL.get(model, model)
            pts = [(SIZE_LADDER_N[t], series[(model, t)][key]) for t in present_tags
                  if (model, t) in series and series[(model, t)][key] is not None]
            if not pts:
                continue
            xv, yv = zip(*pts)
            ax.plot(xv, yv, marker="o", ms=4.5, lw=1.8, color=color, label=label)
        ax.set_title("JEE Advanced", fontsize=10)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_xticks(xs)
        ax.set_xticklabels(xticklabels, rotation=20, ha="right", fontsize=8)
        ax.grid(alpha=0.25, lw=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylabel(ylab)
        ax.set_xlabel("registry size (types T / theorems Th)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(4, max(1, len(h))),
               frameon=False, fontsize=9)
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    stem = "vocab_ladder"
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "{}.{}".format(stem, ext), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote " + str(OUT / (stem + ".png")))


# --------------------------------------------------------------- figures
def figures(per_pass, cumul, cov, maxk):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    exams = [e for e in EXAM_ORDER if any(k[1] == e for k in cumul)]
    models = sorted({k[0] for k in cumul} - FIGURE_EXCLUDE)
    ks = list(range(1, maxk + 1))

    # No figure title: the paper caption carries it. What each panel measures:
    #   cumulative -- of ALL problems, share correct by pass <= k
    #   per-pass   -- of attempts made AT pass k (a harder residue each pass)
    #   coverage   -- share of steps subject to verification at pass k
    panels = [
        (cumul, "accuracy", "correction_budget_cumulative"),
        (per_pass, "accuracy", "correction_budget_perpass"),
        (cov, "coverage", "correction_budget_coverage"),
    ]

    for data, ylab, stem in panels:
        ncol = min(3, len(exams)) or 1
        nrow = (len(exams) + ncol - 1) // ncol
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.1 * nrow),
                                 sharex=True, sharey=True, squeeze=False)
        for idx, exam in enumerate(exams):
            ax = axes[idx // ncol][idx % ncol]
            for model in models:
                xs, yy = [], []
                for k in ks:
                    v = data.get((model, exam, k), [])
                    if v:
                        xs.append(k)
                        yy.append(_mean(v))
                if not xs:
                    continue
                ax.plot(xs, yy, marker="o", ms=4.5, lw=1.8,
                        color=MODEL_COLOR.get(model, "#888888"),
                        label=MODEL_LABEL.get(model, model))
            n1 = max((len(data.get((m, exam, 1), [])) for m in models), default=0)
            ax.set_title("{}  (n={})".format(EXAM_LABEL.get(exam, exam), n1), fontsize=10)
            ax.set_ylim(-0.03, 1.03)
            ax.set_xticks(ks)
            ax.grid(alpha=0.25, lw=0.6)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        for j in range(len(exams), nrow * ncol):
            axes[j // ncol][j % ncol].axis("off")
        for r in range(nrow):
            axes[r][0].set_ylabel(ylab)
        for c in range(ncol):
            axes[nrow - 1][c].set_xlabel("correction pass $k$")
        h, l = axes[0][0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=min(4, max(1, len(models))),
                   frameon=False, fontsize=9)
        fig.tight_layout(rect=[0, 0.08, 1, 1])
        for ext in ("png", "pdf"):
            fig.savefig(OUT / "{}.{}".format(stem, ext), dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("wrote " + str(OUT / (stem + ".png")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--audited-tags", default=",".join(AUDITED_TAGS))
    ap.add_argument("--preaudit-tag", default=PREAUDIT_TAG)
    ap.add_argument("--size-tags", default=",".join(SIZE_LADDER_TAGS),
                    help="registry-size ladder tags; absent tags are reported as not run")
    ap.add_argument("--audit-tags",
                    default=",".join(t for tags in AUDIT_ARM_TAGS.values() for t in tags
                                     if t not in (PREAUDIT_TAG, "mt-audited-jee-22T75Th")),
                    help="extra audit-arm tags beyond the pre-audit and shipped ones")
    args = ap.parse_args()
    if not (args.table or args.figures):
        args.table = args.figures = True

    tags = [t for t in args.audited_tags.split(",") if t]
    post = load_mathtypes(tags)
    pre = load_mathtypes([args.preaudit_tag])
    direct = load_direct()
    size_rows = load_mathtypes([t for t in args.size_tags.split(",") if t])
    audit_rows = load_mathtypes([t for t in args.audit_tags.split(",") if t])
    print("loaded: post-audit {} cells / pre-audit {} / direct {} / size-ladder {} "
          "/ audit-arms {}".format(len(post), len(pre), len(direct),
                                    len(size_rows), len(audit_rows)))

    per_pass, cumul, cov, maxk, ungrade, unmatched, _ = correction_budget(post)
    print("correction budget: max pass {}, {} ungradeable, {} unmatched uids".format(
        maxk, ungrade, unmatched))

    OUT.mkdir(parents=True, exist_ok=True)
    if args.table:
        with open(OUT / "ablation_tables.txt", "w", encoding="utf-8") as f:
            table_correction_budget(per_pass, cumul, cov, maxk, f)
            table_registry_generation(pre, post, f)
            table_formalization_tax(post, direct, f)
            table_registry_size(size_rows, f)
            table_audit_arms(pre + post + audit_rows, f)
        write_csv(per_pass, cumul, cov, maxk)
        print((OUT / "ablation_tables.txt").read_text(encoding="utf-8"))
    if args.figures:
        figures(per_pass, cumul, cov, maxk)
        vocab_ladder_figures(size_rows)


if __name__ == "__main__":
    main()
