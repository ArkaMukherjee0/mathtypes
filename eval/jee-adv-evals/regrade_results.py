"""
Offline re-grade of stored hard-subset MathTypes results.

WHY THIS EXISTS
---------------
`graded` in a result.json is computed at write time by
hardset_mathtypes_runner.grade_against_truth(), which reads the model's final
claimed value out of the stored verification report. If the grading path was
broken when a run was written, every cell of that run is scored wrong and the
only previous way to fix it was to re-run the model -- paying the full API cost
again to regenerate output that is already sitting on disk.

It isn't necessary. Each pass in a result.json carries its own `mt_code`
verbatim, so the entire compile -> verify -> extract -> grade chain can be
replayed locally against the current code and the current registry, with zero
API calls. That is all this script does.

The concrete incident it was written for: the eval's compile_mt was pointed at
mathtypes_v0.2.0/pipeline/verifier.py, whose verify_annotation did not copy
`claimed_result` into its step_results (mathtypes-v0.1.0/verifier.py does, and
carries a comment warning about exactly this). Every downstream extractor got
"" back and scored the question `no_answer`, so mt-audited-tmua-26T56Th graded
0/18 even though 11 of those 18 cells were CORRECT on the MathTypes verdict.

WHAT IT DOES NOT DO
-------------------
It never calls an LLM and never invents a result. A cell whose passes contain
no compilable mt_code stays ungraded -- it is reported, not repaired. This is
strictly a re-scoring of output the model already produced, so it cannot bias
the eval the way re-rolling a wrong answer would.

Usage (from eval/jee-adv-evals/):
    python regrade_results.py --run-tag mt-audited-tmua-26T56Th --dry-run
    python regrade_results.py --run-tag mt-audited-tmua-26T56Th
    python regrade_results.py --run-tag mt-audited-jee-22T75Th --models gemma-4-31b
    python regrade_results.py --all --dry-run
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT / "mathtypes_v0.2.0"))

import jee_eval_runner as jer  # noqa: E402
import hardset_mathtypes_runner as hm  # noqa: E402
from exam_eval import scoring as ee_scoring  # noqa: E402

RESULTS_ROOT = Path(__file__).resolve().parent / "results_hardset_mathtypes"
# --registry: the registry an ablation tag was run with, instead of the exam's own.
REGISTRY_OVERRIDE: "Path | None" = None


def _registry_for(exam: str, cache: dict) -> dict:
    """Load (and memoize) the registry an exam's cells must be verified against.

    Uses hardset_mathtypes_runner's own per-exam resolution so this can never
    drift from what the runner itself would have used for the same cell.
    """
    if exam not in cache:
        path = REGISTRY_OVERRIDE or hm.registry_path_for_exam(exam)
        cache[exam] = json.load(open(path, encoding="utf-8"))
    return cache[exam]


_MANIFEST_CACHE: "dict[str, dict]" = {}


def _manifest_truth() -> "dict[str, dict]":
    """uid -> the manifest's CURRENT answer_format / correct_answer.

    A result.json snapshots the ground truth it was graded against at write
    time. That snapshot is exactly what must NOT be trusted here: the reason to
    re-grade is often that the manifest's own key or format was wrong and has
    since been corrected, and re-reading the cell's stale copy would reproduce
    the original verdict while looking like it had done the work. The manifest
    is the source of truth for exam_eval rows, so it is re-read now.

    jee_advanced rows are not in this manifest and keep their stored fields,
    which for them is correct -- their ground truth comes from jee_data.
    """
    if not _MANIFEST_CACHE and hm.MANIFEST.exists():
        import csv
        for r in csv.DictReader(open(hm.MANIFEST, encoding="utf-8")):
            _MANIFEST_CACHE[r["uid"]] = {
                "answer_format": (r.get("answer_format") or "").strip(),
                "correct_answer": r.get("correct_answer", ""),
            }
    return _MANIFEST_CACHE


def _rewrite_run_summary(run_dir: Path, results: "list[dict]") -> None:
    """Refresh run_summary.json from the regraded cells, preserving its header.

    Recomputes both the MathTypes stats block and the graded block from the
    cells as they now stand, so nothing in the tree still reports the verdict
    this script just replaced.
    """
    path = run_dir / "run_summary.json"
    prev = {}
    if path.exists():
        try:
            prev = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    stats = jer.aggregate_single_run(results)
    stats["graded"] = hm.aggregate_graded(results)
    path.write_text(json.dumps({
        "model": prev.get("model", ""),
        "run_number": prev.get("run_number"),
        "timestamp": prev.get("timestamp"),
        "regraded_at": datetime.now().isoformat(),
        "stats": stats,
        "results": [{k: v for k, v in r.items() if k != "_run_key"} for r in results],
    }, indent=2, default=str), encoding="utf-8")


def _rewrite_aggregate(model_dir: Path, results: "list[dict]") -> None:
    """Refresh aggregate.json's graded block (and the assay confidences) from
    the regraded cells, keeping every other field the run wrote."""
    path = model_dir / "aggregate.json"
    if not path.exists():
        return
    try:
        agg = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return
    by_run: "dict[str, list[dict]]" = {}
    for r in results:
        by_run.setdefault(r.get("_run_key", ""), []).append(r)
    run_stats = [jer.aggregate_single_run(v) for v in by_run.values() if v]
    if run_stats:
        # aggregate_multi_run already carries total_tokens through.
        agg["mathtypes_aggregate"] = jer.aggregate_multi_run(run_stats)
        agg["per_run_stats"] = run_stats
    agg["graded_aggregate"] = hm.aggregate_graded(results)
    agg["regraded_at"] = datetime.now().isoformat()
    path.write_text(json.dumps(agg, indent=2, default=str), encoding="utf-8")


def _relabeller_for(exam: str, legacy_letter_labels: bool):
    """The claim translation this cell needs, or None.

    Only for results written before the prompt learned each paper's own option
    labels: those cells answer A/B/C/D even on a paper keyed 1/2/3/4. See
    hardset_mathtypes_runner.remap_letter_labels_to_digits.
    """
    if not legacy_letter_labels:
        return None
    try:
        from exam_eval import config as ee_config
        spec = ee_config.EXAMS.get(exam)
    except Exception:
        return None
    if spec is None or getattr(spec, "option_labels", "letters") != "digits":
        return None
    return hm.remap_letter_labels_to_digits


def regrade_cell(result: dict, registry: dict,
                 legacy_letter_labels: bool = False) -> "tuple[dict, bool]":
    """Replay compile+verify for every pass, then re-grade. Returns
    (updated_result, changed)."""
    qtype = result.get("question_type", "MCQ-Single")
    answer = result.get("correct_answer", "")
    fmt = result.get("answer_format")

    truth = _manifest_truth().get(result.get("uid") or "")
    if truth and truth["answer_format"]:
        fmt = truth["answer_format"]
        answer = truth["correct_answer"]
        qtype = hm.FORMAT_TO_QTYPE.get(fmt, qtype)
        # Keep the cell's own copy consistent with what it was just graded
        # against, so a later reader isn't shown two different answer keys.
        result["question_type"] = qtype
        result["answer_format"] = fmt
        result["correct_answer"] = answer

    problem = {
        "question_type": qtype,
        "answer": answer,
        "answer_format": fmt,
    }

    rebuilt = 0
    for pa in result.get("passes", []):
        mt_code = pa.get("mt_code")
        if not mt_code:
            continue
        try:
            with redirect_stdout(io.StringIO()):
                _ir, report, _out = jer.compile_mt(mt_code, registry)
        except Exception:
            continue
        if report is None:
            # A pass that genuinely does not compile has no report to store;
            # leave whatever is there rather than deleting evidence.
            continue
        pa["report_data"] = report
        rebuilt += 1

    before = json.dumps(result.get("graded"), sort_keys=True, default=str)
    relabel = _relabeller_for(result.get("exam") or "", legacy_letter_labels)
    result["graded"] = hm.grade_against_truth(result, problem, relabel_claim=relabel)
    result["regraded_at"] = datetime.now().isoformat()
    after = json.dumps(result.get("graded"), sort_keys=True, default=str)
    return result, (before != after or rebuilt > 0)


def main():
    ap = argparse.ArgumentParser(description="Offline re-grade of stored MathTypes eval results")
    ap.add_argument("--run-tag", default=None, help="run tag under results_hardset_mathtypes/")
    ap.add_argument("--all", action="store_true", help="every run tag found")
    ap.add_argument("--models", default=None, help="comma-separated model slugs (default: all present)")
    ap.add_argument("--dry-run", action="store_true", help="report what would change; write nothing")
    ap.add_argument("--legacy-letter-labels", action="store_true",
                     help="for digit-keyed exams (CSIR-NET), translate the stored A/B/C/D claim "
                          "into the paper's own 1/2/3/4 labels before scoring. Use ONLY on runs "
                          "produced before the prompt learned per-exam option labels -- on a "
                          "post-fix run the model already answers in digits and this is a no-op "
                          "at best. The raw claim is preserved in extracted_answer either way.")
    ap.add_argument("--format-policy", choices=("exam-native", "strict-string"), default=None,
                    help="how to grade a row whose manifest answer_format is empty -- the "
                         "35 jee_advanced rows. Shared with the direct and baseline "
                         "re-scorers (exam_eval/scoring.py); whichever is chosen must be "
                         "applied to every method's tree in the same pass, or the "
                         "cross-method comparison is void.")
    ap.add_argument("--registry", default=None,
                    help="verify against this registry instead of the exam's own -- required for "
                         "a tag run with hardset_mathtypes_runner --registry (an ablation)")
    args = ap.parse_args()
    if args.registry:
        global REGISTRY_OVERRIDE
        REGISTRY_OVERRIDE = Path(args.registry)
        if not REGISTRY_OVERRIDE.exists():
            raise SystemExit(f"--registry not found: {REGISTRY_OVERRIDE}")
    if args.format_policy:
        ee_scoring.set_format_policy(args.format_policy)
    print(f"format policy: {ee_scoring.format_policy()}")

    if not args.run_tag and not args.all:
        raise SystemExit("pass --run-tag <tag> or --all")

    tags = ([p for p in sorted(RESULTS_ROOT.iterdir()) if p.is_dir()]
            if args.all else [RESULTS_ROOT / args.run_tag])
    want_models = {s.strip() for s in args.models.split(",")} if args.models else None
    cache: dict = {}

    for tag_dir in tags:
        if not tag_dir.exists():
            raise SystemExit(f"no such run tag: {tag_dir}")
        print(f"\n{'='*66}\n  {tag_dir.name}\n{'='*66}")
        for model_dir in sorted(p for p in tag_dir.iterdir() if p.is_dir()):
            if want_models and model_dir.name not in want_models:
                continue
            changed = flipped = total = 0
            correct_before = correct_after = 0
            all_regraded: "list[dict]" = []
            for run_dir in sorted(model_dir.glob("run_*")):
                run_regraded: "list[dict]" = []
                for prob_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
                    rp = prob_dir / "result.json"
                    if not rp.exists():
                        continue
                    result = json.loads(rp.read_text(encoding="utf-8"))
                    exam = result.get("exam") or "jee_advanced"
                    was = bool((result.get("graded") or {}).get("is_correct"))
                    try:
                        updated, did = regrade_cell(result, _registry_for(exam, cache),
                                                    legacy_letter_labels=args.legacy_letter_labels)
                    except SystemExit:
                        raise
                    except Exception as e:
                        print(f"    {prob_dir.name}: SKIPPED — {e}")
                        continue
                    now = bool((updated.get("graded") or {}).get("is_correct"))
                    total += 1
                    correct_before += was
                    correct_after += now
                    changed += did
                    flipped += (was != now)
                    if not args.dry_run:
                        rp.write_text(json.dumps(updated, indent=2, default=str), encoding="utf-8")
                    # Tagged only AFTER the cell is on disk -- this is a
                    # grouping key for the aggregate rebuild below, not part of
                    # the result schema, and must not end up in result.json.
                    updated["_run_key"] = run_dir.name
                    run_regraded.append(updated)
                all_regraded += run_regraded
                # The per-run summary carries its own copy of every result plus
                # the run's stats. Leaving it untouched used to strand it at the
                # pre-regrade numbers, so a reader who opened run_summary.json
                # instead of walking the cells saw the verdict this script had
                # just corrected.
                if run_regraded and not args.dry_run:
                    _rewrite_run_summary(run_dir, run_regraded)
            if all_regraded and not args.dry_run:
                _rewrite_aggregate(model_dir, all_regraded)
            if total:
                pb = correct_before / total * 100
                pa_ = correct_after / total * 100
                print(f"  {model_dir.name:42s} {total:4d} cells | "
                      f"graded {correct_before:3d}/{total} ({pb:5.1f}%) -> "
                      f"{correct_after:3d}/{total} ({pa_:5.1f}%) | flipped={flipped}")
    if args.dry_run:
        print("\n[DRY RUN] nothing written.")


if __name__ == "__main__":
    main()
