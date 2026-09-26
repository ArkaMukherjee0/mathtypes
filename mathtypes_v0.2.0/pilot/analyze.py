"""Computes the pilot metrics table described in the plan: annotator axis,
cross-model convergence, and reviewer axis (needs human labels for the
ground-truth comparisons).

Expected human label schema, one file per (annotator_slug, problem_id) at
pilot/results/human_labels/<annotator_slug>/<problem_id>.json:
    {
      "overall_verdict": "PASS" | "FAIL",
      "proposal_verdicts": {"<proposal_id>": "ACCEPT" | "REJECT", ...},
      "notes": ""
    }
`proposal_verdicts` keys are the same `id` / `theorem_id` strings the
annotator proposed — this is what reviewer precision/recall/kappa is scored
against. Human labeling itself is a manual step (write the JSON after
reading the annotation + image); there's no separate labeling UI for the
pilot — the production console (pipeline/server.py) is where that ergonomic
investment went, since it's the one you'll use for hundreds of problems, not
a one-time 30-120 problem pilot.

Run from mathtypes_v0.2.0/:  python -m pilot.analyze
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from pipeline import config


def load_all(glob_root: Path, depth: int) -> list[dict]:
    pattern = "*/" * depth + "*.json"
    out = []
    for p in sorted(glob_root.glob(pattern)):
        try:
            out.append(config.load_json(p))
        except Exception:
            continue
    return out


def cohens_kappa(pairs: list[tuple]) -> float | None:
    n = len(pairs)
    if n == 0:
        return None
    labels = sorted({l for pair in pairs for l in pair})
    po = sum(1 for a, b in pairs if a == b) / n
    a_counts = Counter(a for a, _ in pairs)
    b_counts = Counter(b for _, b in pairs)
    pe = sum((a_counts[l] / n) * (b_counts[l] / n) for l in labels)
    if pe >= 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def precision_recall(pairs: list[tuple], positive: str) -> tuple:
    tp = sum(1 for pred, truth in pairs if pred == positive and truth == positive)
    fp = sum(1 for pred, truth in pairs if pred == positive and truth != positive)
    fn = sum(1 for pred, truth in pairs if pred != positive and truth == positive)
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    return precision, recall


def fleiss_kappa_binary(items: list, raters: list[str], judgment: dict) -> float | None:
    """Standard Fleiss' kappa for a 2-category (binary) rating, `judgment`
    keyed by (rater, item) -> 0/1. Distinct from cohens_kappa above, which is
    pairwise (reviewer vs. human); this generalizes to N>2 independent
    raters all judging the same items, which is what "inter-annotator
    reliability across annotator models" actually calls for."""
    n = len(raters)
    N = len(items)
    if N == 0 or n < 2:
        return None
    P_i, cat_totals = [], [0, 0]
    for it in items:
        counts = [0, 0]
        for r in raters:
            counts[judgment[(r, it)]] += 1
        cat_totals[0] += counts[0]
        cat_totals[1] += counts[1]
        P_i.append(sum(c * (c - 1) for c in counts) / (n * (n - 1)))
    P_bar = sum(P_i) / N
    p_j = [c / (N * n) for c in cat_totals]
    P_e = sum(p * p for p in p_j)
    if P_e >= 1.0:
        return 1.0
    return (P_bar - P_e) / (1 - P_e)


def inter_annotator_reliability() -> dict:
    """How much do independent annotator models agree with each other, as
    opposed to how any one of them compares to a reviewer or human label
    (that's reviewer_metrics/cohens_kappa above). Two complementary views:
    (1) Fleiss' kappa on the binary judgment "does this problem need >=1 new
    type/theorem proposal?" across all annotators jointly -- do models even
    agree on WHETHER a registry gap exists; (2) mean pairwise Jaccard
    overlap on the actual proposed concept-id sets, restricted to problems
    where both members of the pair proposed something -- given they agree a
    gap exists, do they agree on WHAT it is. Only problems where every
    annotator produced a usable (non-flagged) annotation are included, so
    the rater set is complete for every item (Fleiss' kappa requires this)."""
    slugs = sorted(p.name for p in config.PILOT_ANNOTATIONS_DIR.glob("*") if p.is_dir())
    has_proposals: dict[tuple, int] = {}
    concept_sets: dict[tuple, set] = {}
    problems_seen: set[str] = set()

    for slug in slugs:
        for cell in load_all(config.PILOT_ANNOTATIONS_DIR / slug, 0):
            if cell["_meta"]["flagged"]:
                continue
            pid = cell["_meta"]["problem_id"]
            problems_seen.add(pid)
            ann = cell["annotation"] or {}
            ids = {t.get("id", "").strip().lower() for t in ann.get("new_types", [])} | \
                  {t.get("theorem_id", "").strip().lower() for t in ann.get("new_theorems", [])}
            ids.discard("")
            has_proposals[(slug, pid)] = 1 if ids else 0
            concept_sets[(slug, pid)] = ids

    complete = sorted(p for p in problems_seen if all((s, p) in has_proposals for s in slugs))
    kappa = fleiss_kappa_binary(complete, slugs, has_proposals)
    n_unanimous = sum(1 for p in complete if len({has_proposals[(s, p)] for s in slugs}) == 1)

    pairwise = {}
    for a, b in combinations(slugs, 2):
        scores = []
        for p in complete:
            sa, sb = concept_sets[(a, p)], concept_sets[(b, p)]
            if not sa and not sb:
                continue
            union = sa | sb
            scores.append(len(sa & sb) / len(union) if union else 0.0)
        pairwise[f"{a}|{b}"] = {"mean_jaccard": sum(scores) / len(scores) if scores else None,
                                 "n_problems": len(scores)}

    return {
        "n_problems_all_annotators_present": len(complete),
        "fleiss_kappa_has_proposals": kappa,
        "unanimous_has_proposals_rate": n_unanimous / len(complete) if complete else None,
        "pairwise_concept_jaccard": pairwise,
    }


def _load_reviewer_proposal_decisions(reviewer: str) -> dict[tuple, str]:
    """(annotator_slug, problem_id, proposal_id) -> decision for one
    reviewer, plus a synthetic "__sanity__" pseudo-proposal-id per cell
    carrying the sanity_check verdict. Shared by inter_judge_reliability and
    its per-annotator breakdown so both read the review files exactly once
    per call in the same shape."""
    out = {}
    reviewer_dir = config.PILOT_REVIEWS_DIR / reviewer
    if not reviewer_dir.exists():
        return out
    for annotator_dir in reviewer_dir.glob("*"):
        annotator = annotator_dir.name
        for f in annotator_dir.glob("*.json"):
            problem_id = f.stem
            cell = config.load_json(f)
            review = cell.get("review") or {}
            for pr in review.get("proposal_reviews", []):
                pid, decision = pr.get("proposal_id"), pr.get("decision")
                if pid and decision:
                    out[(annotator, problem_id, pid)] = decision
            sanity = review.get("sanity_check") or {}
            if sanity.get("ran"):
                out[(annotator, problem_id, "__sanity__")] = sanity.get("verdict")
    return out


def _collapse_accept(d: str) -> str:
    return "ACCEPT" if d in ("ACCEPT", "ACCEPT_WITH_CHANGES") else d


def bootstrap_ci(pairs: list[tuple], stat_fn, n_resamples: int = 10000, seed: int = 20260805) -> tuple:
    """Percentile-method 95% CI for `stat_fn(pairs)` (e.g. raw agreement or
    cohens_kappa) by resampling `pairs` with replacement. Returns (lo, hi),
    or (None, None) if there's nothing to resample. Not the analytic kappa
    variance formula (Fleiss et al.) -- bootstrap avoids deriving/trusting
    that formula separately for the two statistics this reports (raw
    agreement and kappa) and degrades gracefully at the small per-annotator
    sample sizes here (n as low as ~20) where the asymptotic formula is
    weakest anyway."""
    if not pairs:
        return None, None
    rng = random.Random(seed)
    n = len(pairs)
    stats = []
    for _ in range(n_resamples):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        v = stat_fn(sample)
        if v is not None:
            stats.append(v)
    if not stats:
        return None, None
    stats.sort()
    lo = stats[int(0.025 * len(stats))]
    hi = stats[min(int(0.975 * len(stats)), len(stats) - 1)]
    return lo, hi


def inter_judge_reliability_by_annotator(reviewer_a: str, reviewer_b: str) -> dict:
    """inter_judge_reliability, broken out per annotator model instead of
    pooled -- answers "for THIS annotator's proposals specifically, how
    often do the two judges agree?" rather than the pooled-across-everyone
    figure, which can hide an annotator-specific pattern (e.g. the judges
    disagree more on borderline/creative proposals than on obviously-bad
    ones). Each per-annotator n is roughly total/7, so bootstrap CIs are
    reported alongside every point estimate -- at n in the 20-90 range a
    kappa of e.g. 0.30 is not the same claim with n=90 as with n=20, and the
    CI width is how that difference actually shows up."""
    a_decisions = _load_reviewer_proposal_decisions(reviewer_a)
    b_decisions = _load_reviewer_proposal_decisions(reviewer_b)
    common = set(a_decisions) & set(b_decisions)
    common_proposals = [k for k in common if k[2] != "__sanity__"]

    by_annotator: dict[str, list[tuple]] = defaultdict(list)
    for k in common_proposals:
        by_annotator[k[0]].append((a_decisions[k], b_decisions[k]))

    def raw_agreement(pairs):
        return sum(1 for a, b in pairs if a == b) / len(pairs) if pairs else None

    out = {}
    for annotator, pairs in sorted(by_annotator.items()):
        binary_pairs = [(_collapse_accept(a), _collapse_accept(b)) for a, b in pairs]
        agree_lo, agree_hi = bootstrap_ci(binary_pairs, raw_agreement)
        kappa_lo, kappa_hi = bootstrap_ci(binary_pairs, cohens_kappa)
        n_a_lenient = sum(1 for a, b in binary_pairs if a == "ACCEPT" and b == "REJECT")
        n_b_lenient = sum(1 for a, b in binary_pairs if a == "REJECT" and b == "ACCEPT")
        out[annotator] = {
            "n": len(pairs),
            "raw_agreement_binary": raw_agreement(binary_pairs),
            "raw_agreement_binary_ci95": [agree_lo, agree_hi],
            "kappa_binary": cohens_kappa(binary_pairs),
            "kappa_binary_ci95": [kappa_lo, kappa_hi],
            f"n_{reviewer_a}_more_lenient": n_a_lenient,
            f"n_{reviewer_b}_more_lenient": n_b_lenient,
        }
    return out


def inter_judge_reliability(reviewer_a: str, reviewer_b: str) -> dict:
    """Cohen's kappa BETWEEN the two reviewers themselves, as opposed to
    inter_annotator_reliability (annotators vs. each other) or
    reviewer_metrics's self_preference_bias (a reviewer vs. itself). Pairs up
    each (annotator_slug, problem_id, proposal_id) that both reviewers judged
    and compares their decisions directly -- this is the number that answers
    "if you swapped the judge, would the verdict change?" independent of
    which annotator produced the proposal. Requires both reviewers to have
    reviewed the same cells (full/near-full coverage on both sides), which
    only became true once the pilot moved to 2 reviewers at 210/210 each."""
    a_decisions = _load_reviewer_proposal_decisions(reviewer_a)
    b_decisions = _load_reviewer_proposal_decisions(reviewer_b)
    common = set(a_decisions) & set(b_decisions)

    proposal_pairs = [(a_decisions[k], b_decisions[k]) for k in common if k[2] != "__sanity__"]
    sanity_pairs = [(a_decisions[k], b_decisions[k]) for k in common if k[2] == "__sanity__"]

    def collapse(d: str) -> str:
        return "ACCEPT" if d in ("ACCEPT", "ACCEPT_WITH_CHANGES") else d
    binary_pairs = [(collapse(a), collapse(b)) for a, b in proposal_pairs]

    n_a_lenient = sum(1 for a, b in binary_pairs if a == "ACCEPT" and b == "REJECT")
    n_b_lenient = sum(1 for a, b in binary_pairs if a == "REJECT" and b == "ACCEPT")

    return {
        "reviewer_a": reviewer_a, "reviewer_b": reviewer_b,
        "n_common_proposal_judgments": len(proposal_pairs),
        "raw_agreement_3way": (sum(1 for a, b in proposal_pairs if a == b) / len(proposal_pairs)
                                if proposal_pairs else None),
        "kappa_3way": cohens_kappa(proposal_pairs),
        "raw_agreement_binary": (sum(1 for a, b in binary_pairs if a == b) / len(binary_pairs)
                                  if binary_pairs else None),
        "kappa_binary": cohens_kappa(binary_pairs),
        f"n_disagreements_{reviewer_a}_more_lenient": n_a_lenient,
        f"n_disagreements_{reviewer_b}_more_lenient": n_b_lenient,
        "n_common_sanity_judgments": len(sanity_pairs),
        "kappa_sanity": cohens_kappa(sanity_pairs),
    }


def _sanity_concern_rates() -> dict:
    """For annotations that proposed nothing, what fraction of independent
    reviewers judged the type usage as CONCERNS (review.md's sanity-check
    branch)? Reviewer-agnostic by construction (averages across every
    reviewer that scored that annotator) since the pilot must not let one
    reviewer's opinion bias what's being compared. This is the pilot's
    disambiguator for the question "is this annotator's informal_step usage
    a genuine registry gap or laziness?" — the production orchestrator
    instead ACTS on this signal (orchestrator.py:enforce_sanity_check) since
    it only ever has one reviewer's opinion to work with; here it stays a
    measurement, not a gate, precisely because 4 independent opinions exist
    to compare against each other."""
    counts: dict[str, list] = defaultdict(list)  # annotator_slug -> [True/False]
    for reviewer_dir in sorted(config.PILOT_REVIEWS_DIR.glob("*")):
        if not reviewer_dir.is_dir():
            continue
        for annotator_dir in sorted(reviewer_dir.glob("*")):
            slug = annotator_dir.name
            for f in sorted(annotator_dir.glob("*.json")):
                cell = config.load_json(f)
                sanity = (cell.get("review") or {}).get("sanity_check", {})
                if sanity.get("ran"):
                    counts[slug].append(sanity.get("verdict") == "CONCERNS")
    return {slug: {"n": len(v), "concern_rate": sum(v) / len(v) if v else None}
            for slug, v in counts.items()}


def annotator_metrics() -> dict:
    report = {}
    concern_rates = _sanity_concern_rates()
    for model_dir in sorted(config.PILOT_ANNOTATIONS_DIR.glob("*")):
        if not model_dir.is_dir():
            continue
        slug = model_dir.name
        cells = load_all(model_dir, 0)
        n = len(cells)
        if n == 0:
            continue
        flagged = [c for c in cells if c["_meta"]["flagged"]]
        ok = [c for c in cells if not c["_meta"]["flagged"]]
        first_pass = [c for c in ok if c["_meta"]["attempts_used"] == 1]

        coverages, accuracies, proposals_per, reuse_rates, informal_rates = [], [], [], [], []
        for c in ok:
            ann = c["annotation"] or {}
            summary = ann.get("summary", {})
            if "type_coverage" in summary:
                coverages.append(summary["type_coverage"])
            vr = c.get("verify_report") or {}
            if vr.get("accuracy") is not None:
                accuracies.append(vr["accuracy"])
            new_ids = {t["id"] for t in ann.get("new_types", [])} | {t["theorem_id"] for t in ann.get("new_theorems", [])}
            proposals_per.append(len(new_ids))
            steps = ann.get("solution_steps", [])
            if steps:
                canonical = sum(1 for s in steps if s.get("type_id") not in new_ids
                                 and (s.get("type_id") != "apply_theorem"
                                      or (s.get("inputs", {}) or {}).get("theorem") not in new_ids))
                reuse_rates.append(canonical / len(steps))
                informal_rates.append(sum(1 for s in steps if s.get("type_id") == "informal_step") / len(steps))

        def avg(xs):
            return sum(xs) / len(xs) if xs else None

        report[slug] = {
            "n_problems": n,
            "flagged_rate": len(flagged) / n,
            "first_pass_rate": len(first_pass) / len(ok) if ok else None,
            "avg_attempts": avg([c["_meta"]["attempts_used"] for c in ok]),
            "avg_type_coverage": avg(coverages),
            "avg_informal_step_rate": avg(informal_rates),
            "no_proposal_sanity_concern_rate": concern_rates.get(slug, {}).get("concern_rate"),
            "no_proposal_sanity_concern_n": concern_rates.get(slug, {}).get("n", 0),
            "avg_verify_accuracy": avg(accuracies),
            "avg_proposals_per_problem": avg(proposals_per),
            "avg_registry_reuse_rate": avg(reuse_rates),
            "avg_cost_usd": avg([c["_meta"]["cost_usd"] for c in cells]),
            "total_cost_usd": sum(c["_meta"]["cost_usd"] for c in cells),
            "avg_wall_s": avg([c["_meta"]["wall_s"] for c in cells]),
        }
    return report


def cross_model_convergence() -> dict:
    """For each problem, which proposed concept ids were proposed by how
    many distinct annotators. Exact-string match on id/theorem_id after
    normalization — a real semantic-dedup pass (embeddings) would catch
    paraphrased proposals this misses; treat this as a lower bound."""
    by_problem: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for model_dir in sorted(config.PILOT_ANNOTATIONS_DIR.glob("*")):
        if not model_dir.is_dir():
            continue
        slug = model_dir.name
        for cell in load_all(model_dir, 0):
            if cell["_meta"]["flagged"]:
                continue
            ann = cell["annotation"] or {}
            pid = cell["_meta"]["problem_id"]
            for t in ann.get("new_types", []):
                key = t.get("id", "").strip().lower()
                if key:
                    by_problem[pid][key].add(slug)
            for t in ann.get("new_theorems", []):
                key = t.get("theorem_id", "").strip().lower()
                if key:
                    by_problem[pid][key].add(slug)

    histogram = Counter()
    convergent_concepts = []
    for pid, concepts in by_problem.items():
        for concept, annotators in concepts.items():
            histogram[len(annotators)] += 1
            if len(annotators) >= 3:
                convergent_concepts.append({"problem_id": pid, "concept": concept,
                                             "annotators": sorted(annotators)})
    return {"convergence_histogram": dict(sorted(histogram.items())),
            "concepts_with_3plus_convergence": convergent_concepts}


def reviewer_metrics(variant_hint: str = "crossed") -> dict:
    human_labels: dict[tuple, dict] = {}
    for model_dir in sorted(config.PILOT_HUMAN_LABELS_DIR.glob("*")):
        if not model_dir.is_dir():
            continue
        for f in sorted(model_dir.glob("*.json")):
            try:
                human_labels[(model_dir.name, f.stem)] = config.load_json(f)
            except Exception:
                continue

    report = {}
    self_accept, other_accept = defaultdict(list), defaultdict(list)

    for reviewer_dir in sorted(config.PILOT_REVIEWS_DIR.glob("*")):
        if not reviewer_dir.is_dir():
            continue
        reviewer_slug = reviewer_dir.name
        proposal_pairs, sanity_pairs = [], []
        for annotator_dir in sorted(reviewer_dir.glob("*")):
            annotator_slug = annotator_dir.name
            for f in sorted(annotator_dir.glob("*.json")):
                cell = config.load_json(f)
                review = cell.get("review") or {}
                problem_id = f.stem
                label = human_labels.get((annotator_slug, problem_id))

                for pr in review.get("proposal_reviews", []):
                    decision = pr.get("decision")
                    is_self = annotator_slug == reviewer_slug
                    if decision == "ACCEPT":
                        (self_accept if is_self else other_accept)[reviewer_slug].append(1)
                    elif decision == "REJECT":
                        (self_accept if is_self else other_accept)[reviewer_slug].append(0)
                    if label and pr.get("proposal_id") in label.get("proposal_verdicts", {}):
                        proposal_pairs.append((decision, label["proposal_verdicts"][pr["proposal_id"]]))

                sanity = review.get("sanity_check", {})
                if sanity.get("ran") and label and "overall_verdict" in label:
                    model_says_pass = sanity.get("verdict") == "PASS"
                    human_says_pass = label["overall_verdict"] == "PASS"
                    sanity_pairs.append(("PASS" if model_says_pass else "CONCERNS",
                                         "PASS" if human_says_pass else "CONCERNS"))

        precision, recall = precision_recall(proposal_pairs, positive="REJECT")
        report[reviewer_slug] = {
            "n_proposal_labels": len(proposal_pairs),
            "kappa_vs_human_on_proposals": cohens_kappa(proposal_pairs),
            "reject_precision_vs_human": precision,
            "reject_recall_vs_human": recall,
            "n_sanity_labels": len(sanity_pairs),
            "kappa_vs_human_on_sanity": cohens_kappa(sanity_pairs),
        }

    for slug in set(list(self_accept) + list(other_accept)):
        s = self_accept.get(slug, [])
        o = other_accept.get(slug, [])
        s_rate = sum(s) / len(s) if s else None
        o_rate = sum(o) / len(o) if o else None
        report.setdefault(slug, {})["self_preference_bias"] = (
            (s_rate - o_rate) if (s_rate is not None and o_rate is not None) else None
        )
        report[slug]["self_accept_rate_n"] = len(s)
        report[slug]["other_accept_rate_n"] = len(o)

    return report


def refit_estimates() -> dict:
    """Re-derives config.COST_ESTIMATE's calls_per_problem and avg token
    counts from the actual ledger, so a wider pilot run can sharpen the
    ±60% prior instead of just costing more against it."""
    if not config.PILOT_LEDGER_PATH.exists():
        return {}
    by_stage = defaultdict(list)
    cells_seen = set()
    with open(config.PILOT_LEDGER_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not rec.get("ok"):
                continue
            by_stage[rec["stage"]].append(rec)
            if rec["stage"] == "annotate":
                # Per (model, problem) cell, not per problem: dividing by
                # distinct problem_ids counts every annotator model's calls
                # against the same 30 problems, which reported
                # calls_per_problem ~7.07 for a stage that runs once per
                # cell and made config.COST_ESTIMATE unusable as a dry-run
                # basis (it under-estimated by ~3x).
                cells_seen.add((rec["model_slug"], rec["problem_id"]))

    n_problems = len(cells_seen) or 1
    out = {}
    for stage, recs in by_stage.items():
        out[stage] = {
            "in": round(sum(r["prompt_tokens"] for r in recs) / len(recs)),
            "out": round(sum(r["completion_tokens"] for r in recs) / len(recs)),
            "calls_per_problem": round(len(recs) / n_problems, 3),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(config.PILOT_RESULTS_DIR / "analysis_report.json"))
    args = ap.parse_args()

    reviewer_dirs = sorted(p.name for p in config.PILOT_REVIEWS_DIR.glob("*") if p.is_dir())

    report = {
        "annotator_metrics": annotator_metrics(),
        "cross_model_convergence": cross_model_convergence(),
        "inter_annotator_reliability": inter_annotator_reliability(),
        "reviewer_metrics": reviewer_metrics(),
        "refit_cost_estimate": refit_estimates(),
    }
    if len(reviewer_dirs) >= 2:
        # Only meaningful with exactly the current two-reviewer design in
        # mind; with >2 reviewer dirs on disk (e.g. stale ones left from an
        # earlier variant) this compares the first two alphabetically rather
        # than guessing which pair is "the" current judges.
        report["inter_judge_reliability"] = inter_judge_reliability(reviewer_dirs[0], reviewer_dirs[1])
        report["inter_judge_reliability_by_annotator"] = inter_judge_reliability_by_annotator(
            reviewer_dirs[0], reviewer_dirs[1])

    print(json.dumps(report, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    config.save_json_atomic(args.out, report)
    print(f"\nWritten to {args.out}", file=__import__("sys").stderr)


if __name__ == "__main__":
    main()
