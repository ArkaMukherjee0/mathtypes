"""Idempotent pilot grid runner.

The pilot is a grid of cells, each cell a file on disk:
    annotation cell = (annotator_model, problem_id)          -> pilot/results/annotations/<slug>/<id>.json
    review cell      = (reviewer_model, annotator_model, id) -> pilot/results/reviews/<r_slug>/<a_slug>/<id>.json

Presence on disk (with a matching fingerprint) means done. Re-running with a
larger --n only executes the new problems; adding a model only executes that
model's column. This is what makes "start at N=30, dial up if need be" cost
only the delta.

Run from mathtypes_v0.2.0/:
    python -m pilot.run_pilot --n 30 --dry-run
    python -m pilot.run_pilot --n 30
    python -m pilot.run_pilot --n 50            # only runs the 20 new problems
    python -m pilot.run_pilot --n 30 --annotators gemini-3-1-pro,claude-opus-5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from pipeline import config, llm, orchestrator, registry_io


def annotation_path(annotator_slug: str, problem_id: str) -> Path:
    return config.PILOT_ANNOTATIONS_DIR / annotator_slug / f"{problem_id}.json"


def review_path(reviewer_slug: str, annotator_slug: str, problem_id: str) -> Path:
    return config.PILOT_REVIEWS_DIR / reviewer_slug / annotator_slug / f"{problem_id}.json"


def _ledger_append(record: dict) -> None:
    config.PILOT_LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(config.PILOT_LEDGER_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


@dataclass
class CellState:
    kind: str          # "annotation" | "review"
    key: tuple
    path: Path
    exists: bool
    fresh: bool         # fingerprint matches current registry/prompts/model


def classify_annotation_cell(annotator_slug: str, problem_id: str) -> CellState:
    path = annotation_path(annotator_slug, problem_id)
    model = config.MODELS[annotator_slug]
    fp = config.fingerprint_for(model.litellm_id, "annotate")
    exists = path.exists()
    fresh = False
    if exists:
        try:
            data = config.load_json(path)
            fresh = data.get("_meta", {}).get("fingerprint") == fp
        except Exception:
            fresh = False
    return CellState("annotation", (annotator_slug, problem_id), path, exists, fresh)


def classify_review_cell(reviewer_slug: str, annotator_slug: str, problem_id: str) -> CellState:
    path = review_path(reviewer_slug, annotator_slug, problem_id)
    model = config.MODELS[reviewer_slug]
    fp = config.fingerprint_for(model.litellm_id, "review")
    exists = path.exists()
    fresh = False
    if exists:
        try:
            data = config.load_json(path)
            fresh = data.get("_meta", {}).get("fingerprint") == fp
        except Exception:
            fresh = False
    return CellState("review", (reviewer_slug, annotator_slug, problem_id), path, exists, fresh)


def build_grid(problems, annotators: list[str], reviewers: list[str], variant: str,
                reference_annotator: str | None):
    ann_cells = [classify_annotation_cell(a, p.id) for a in annotators for p in problems]

    review_pairs = []
    if variant == "crossed":
        for r in reviewers:
            for a in annotators:
                review_pairs.append((r, a))
    elif variant == "round_robin":
        for r in reviewers:
            for a in annotators:
                if r != a:
                    review_pairs.append((r, a))
    elif variant == "reference":
        if not reference_annotator:
            raise SystemExit("--reference-annotator is required for --variant reference")
        for r in reviewers:
            review_pairs.append((r, reference_annotator))
    else:
        raise SystemExit(f"unknown variant {variant}")

    rev_cells = [classify_review_cell(r, a, p.id) for (r, a) in review_pairs for p in problems]
    return ann_cells, rev_cells


def select_problems(n: int, book: str | None = None, corpus: str = "books",
                     papers: list[str] | None = None):
    """Shared with the GUI pilot tab (pipeline/server.py) so both the CLI
    and the server compute the exact same ordering — filter-then-truncate,
    matching the deterministic-superset guarantee (N=50 is always a
    superset of N=30).

    corpus="training" draws from annotations_training/ instead (default:
    config.PILOT_TRAINING_PAPERS). The shuffle is applied there too: since
    the pilot holds the registry frozen for the whole run, proposals never
    accumulate mid-run, so paper order carries no information and a shuffled
    prefix makes a partial `--n` run a spread across papers rather than
    20 consecutive problems from one."""
    if corpus == "training":
        all_problems = config.iter_training_problems(papers or config.PILOT_TRAINING_PAPERS)
    elif corpus == "books":
        all_problems = config.iter_all_problems()
    else:
        raise SystemExit(f"unknown corpus '{corpus}' (expected 'books' or 'training')")
    if book:
        all_problems = [p for p in all_problems if p.book == book]
    ordered = config.deterministic_pilot_order(all_problems)
    return ordered[:n]


def bucket_cells(cells: list[CellState]):
    done = [c for c in cells if c.exists and c.fresh]
    stale = [c for c in cells if c.exists and not c.fresh]
    missing = [c for c in cells if not c.exists]
    return done, stale, missing


def compute_estimate(to_run_ann: list[CellState], to_run_rev: list[CellState]) -> dict:
    """Structured cost estimate — used by both print_dry_run (CLI) and the
    GUI pilot tab's pre-start estimate. Same math as the original
    print_dry_run, just returned as data instead of printed."""
    e = config.COST_ESTIMATE
    by_model: dict[str, dict] = {}
    total = 0.0

    ann_by_model: dict[str, int] = {}
    for c in to_run_ann:
        ann_by_model[c.key[0]] = ann_by_model.get(c.key[0], 0) + 1
    for slug, n in ann_by_model.items():
        m = config.MODELS[slug]
        per_problem = sum(m.cost(e[stage]["in"], e[stage]["out"]) * e[stage]["calls_per_problem"]
                           for stage in ("annotate", "correct", "justify", "regenerate"))
        cost = per_problem * n
        total += cost
        by_model[f"annotate:{slug}"] = {"n": n, "per_unit": per_problem, "cost_usd": cost}

    rev_by_model: dict[str, int] = {}
    for c in to_run_rev:
        rev_by_model[c.key[0]] = rev_by_model.get(c.key[0], 0) + 1
    for slug, n in rev_by_model.items():
        m = config.MODELS[slug]
        s = e["review"]
        per_review = m.cost(s["in"], s["out"])
        cost = per_review * n
        total += cost
        by_model[f"review:{slug}"] = {"n": n, "per_unit": per_review, "cost_usd": cost}

    return {"by_model": by_model, "total_usd": total,
            "n_annotation_cells": len(to_run_ann), "n_review_cells": len(to_run_rev)}


def print_dry_run(ann_cells: list[CellState], rev_cells: list[CellState],
                   annotators: list[str], reviewers: list[str], refresh: bool):
    a_done, a_stale, a_missing = bucket_cells(ann_cells)
    r_done, r_stale, r_missing = bucket_cells(rev_cells)
    to_run_ann = a_missing + (a_stale if refresh else [])
    to_run_rev = r_missing + (r_stale if refresh else [])

    print(f"\n=== Pilot grid: {len(ann_cells)} annotation cells, {len(rev_cells)} review cells ===")
    print(f"Annotation: {len(a_done)} done, {len(a_stale)} stale, {len(a_missing)} missing"
          + (" (stale WILL be re-run: --refresh)" if refresh and a_stale else
             (" (stale reported only — pass --refresh to re-run)" if a_stale else "")))
    print(f"Review:     {len(r_done)} done, {len(r_stale)} stale, {len(r_missing)} missing"
          + (" (stale WILL be re-run: --refresh)" if refresh and r_stale else
             (" (stale reported only — pass --refresh to re-run)" if r_stale else "")))

    est = compute_estimate(to_run_ann, to_run_rev)
    print("\nEstimated cost for cells that will actually run this invocation:")
    for key, v in est["by_model"].items():
        kind, slug = key.split(":", 1)
        print(f"  {kind:8s}  {slug:20s} x{v['n']:<4d}  ~${v['cost_usd']:.2f}  (${v['per_unit']:.4f}/unit)")

    print(f"\n  TOTAL ESTIMATE: ~${est['total_usd']:.2f}  (+/-60%, proposal rate and correction rate are priors, not measurements)")
    print("\nNo API calls made. Re-run without --dry-run to execute.\n")


def run_annotation_cell(cell: CellState, problem, registry: dict, max_tokens: int | None = None) -> None:
    annotator_slug = cell.key[0]
    model = config.MODELS[annotator_slug]
    print(f"  [annotate] {annotator_slug} x {problem.id} ...", end=" ", flush=True)
    t0 = time.time()

    outcome = orchestrator.annotate_with_self_correction(
        problem, model, registry, ledger_fn=_ledger_append, retry_budget=config.RETRY_BUDGET,
        max_tokens=max_tokens)

    if outcome.has_proposals and not outcome.flagged:
        orchestrator.run_justification(outcome, model, _ledger_append, problem.id)

    fp = config.fingerprint_for(model.litellm_id, "annotate")
    result = {
        "_meta": {
            "fingerprint": fp, "model_slug": annotator_slug, "litellm_id": model.litellm_id,
            "problem_id": problem.id, "ts": time.time(), "wall_s": time.time() - t0,
            "cost_usd": outcome.cost_usd, "attempts_used": outcome.attempts_used,
            "flagged": outcome.flagged, "flag_reason": outcome.flag_reason, "n_calls": len(outcome.calls),
        },
        "annotation": outcome.annotation,
        "verify_report": outcome.verify_report,
        "justification": outcome.justification,
    }
    cell.path.parent.mkdir(parents=True, exist_ok=True)
    config.save_json_atomic(cell.path, result)
    status = "FLAGGED" if outcome.flagged else (
        "OK+proposals" if outcome.has_proposals else "OK")
    print(f"{status}  ${outcome.cost_usd:.4f}  {outcome.attempts_used} attempt(s)")


def run_review_cell(cell: CellState, registry: dict, problems_by_id: dict) -> None:
    reviewer_slug, annotator_slug, problem_id = cell.key
    ann_path = annotation_path(annotator_slug, problem_id)
    if not ann_path.exists():
        print(f"  [review] SKIP {reviewer_slug} <- {annotator_slug} x {problem_id}: annotation cell missing")
        return
    ann_data = config.load_json(ann_path)
    if not ann_data.get("annotation"):
        print(f"  [review] SKIP {reviewer_slug} <- {annotator_slug} x {problem_id}: annotator flagged, no annotation to review")
        return

    problem = problems_by_id[problem_id]
    reviewer = config.MODELS[reviewer_slug]
    print(f"  [review]   {reviewer_slug} <- {annotator_slug} x {problem_id} ...", end=" ", flush=True)

    outcome = orchestrator.AnnotationOutcome(
        annotation=ann_data["annotation"], verify_report=ann_data.get("verify_report"),
        messages=[], attempts_used=0, flagged=False, justification=ann_data.get("justification"))
    result_call, review_json = orchestrator.run_llm_review(problem, outcome, registry, reviewer, _ledger_append)

    fp = config.fingerprint_for(reviewer.litellm_id, "review")
    result = {
        "_meta": {
            "fingerprint": fp, "reviewer_slug": reviewer_slug, "annotator_slug": annotator_slug,
            "problem_id": problem_id, "ts": time.time(), "ok": result_call.ok,
            "cost_usd": result_call.cost_usd, "error": result_call.error,
        },
        "review": review_json,
    }
    cell.path.parent.mkdir(parents=True, exist_ok=True)
    config.save_json_atomic(cell.path, result)
    print("OK" if result_call.ok else f"ERROR: {result_call.error}")


def main():
    ap = argparse.ArgumentParser(description="MathTypes pilot grid runner")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--annotators", default=",".join(config.DEFAULT_ANNOTATOR_SLUGS))
    ap.add_argument("--reviewers", default=",".join(config.DEFAULT_REVIEWER_SLUGS))
    ap.add_argument("--variant", choices=["crossed", "round_robin", "reference"], default="crossed")
    ap.add_argument("--reference-annotator", default=None)
    ap.add_argument("--book", default=None)
    ap.add_argument("--corpus", choices=["books", "training"], default="books",
                    help="books = annotations/ (the N=30 pilot corpus); "
                         "training = annotations_training/ past papers")
    ap.add_argument("--papers", default=None,
                    help="comma-separated training paper keys (--corpus training only); "
                         f"default: {','.join(config.PILOT_TRAINING_PAPERS)}")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="re-run cells whose fingerprint is stale")
    ap.add_argument("--skip-reviews", action="store_true")
    args = ap.parse_args()

    annotators = [s.strip() for s in args.annotators.split(",") if s.strip()]
    reviewers = [s.strip() for s in args.reviewers.split(",") if s.strip()]
    for s in annotators + reviewers:
        if s not in config.MODELS:
            raise SystemExit(f"unknown model slug '{s}'. Known: {list(config.MODELS)}")

    papers = [s.strip() for s in args.papers.split(",") if s.strip()] if args.papers else None
    if papers and args.corpus != "training":
        raise SystemExit("--papers only applies to --corpus training")
    problems = select_problems(args.n, args.book, corpus=args.corpus, papers=papers)
    if len(problems) < args.n:
        print(f"WARNING: requested N={args.n} but only {len(problems)} eligible problems exist.")
    problems_by_id = {p.id: p for p in problems}

    registry = registry_io.load_registry()  # frozen for the whole pilot run — never saved

    ann_cells, rev_cells = build_grid(problems, annotators, reviewers, args.variant, args.reference_annotator)

    if args.dry_run:
        print_dry_run(ann_cells, rev_cells, annotators, reviewers, args.refresh)
        return

    to_run_ann = [c for c in ann_cells if not c.exists or (args.refresh and not c.fresh)]
    print(f"Running {len(to_run_ann)} annotation cell(s) "
          f"({len(ann_cells) - len(to_run_ann)} already done and fresh)...")
    for cell in to_run_ann:
        problem = problems_by_id[cell.key[1]]
        run_annotation_cell(cell, problem, registry)

    if args.skip_reviews:
        print("Skipping review cells (--skip-reviews).")
        return

    to_run_rev = [c for c in rev_cells if not c.exists or (args.refresh and not c.fresh)]
    print(f"Running {len(to_run_rev)} review cell(s) "
          f"({len(rev_cells) - len(to_run_rev)} already done and fresh)...")
    for cell in to_run_rev:
        run_review_cell(cell, registry, problems_by_id)

    print("\nDone. Results under pilot/results/. Run `python -m pilot.analyze` for the metrics table.")


if __name__ == "__main__":
    main()
