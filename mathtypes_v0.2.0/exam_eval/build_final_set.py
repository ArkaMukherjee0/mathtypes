"""Assemble the Full-APE final evaluation set: the five exam_eval exams
(CMI, CSIR-NET, TMUA, IME, ITA) plus the previously-built JEE Advanced hard
subset, into one manifest.

SAT is deliberately NOT a source here (dropped per user decision -- the SAT
hard subset was too easy relative to everything else: it was tiered down to
a 20% failure rate against GPT-5 just to reach a target count, well below
the other two sources' cutoffs). `load_sat()`/`SAT_CSV` were removed rather
than just left unused-by-default, so a stale sat_hard_questions.csv can't
silently sneak back in through a future edit.

IMPORTANT -- the two remaining sources do NOT define "hard" the same way,
and this script deliberately does not paper over that. Each row carries the
raw `num_attempts` / `num_incorrect` / `failure_rate` plus a `filter_regime`
string, so any downstream consumer can re-threshold on a uniform basis
instead of trusting a merged "hard" flag:

    source          judged against            attempts  original cutoff
    exam_eval       3 mid-size OSS models     30        >= 12/30  (40%)
    jee_advanced    GPT-5                      5        >=  3/5   (60%)

One consequence worth stating plainly: JEE hardness is relative to a
frontier closed model; the five exam_eval exams are relative to mid-size
open models. A question hard for the OSS trio may be trivial for GPT-5.
These are not interchangeable difficulty signals -- prefer
`--min-failure-rate` over the per-source cutoffs when you need one
comparable pool.

Usage (from mathtypes_v0.2.0/):
    python -m exam_eval.build_final_set --dry-run
    python -m exam_eval.build_final_set --apply
    python -m exam_eval.build_final_set --apply --threshold 12
    python -m exam_eval.build_final_set --apply --exam-threshold oxford_tmua=9
    python -m exam_eval.build_final_set --apply --min-failure-rate 0.4

--threshold is GLOBAL across the five exam_eval exams, which is rarely what
you want when one exam misbehaves. TMUA is the standing example: the screening
panel scores 93.7% on it, so only 6 of 200 questions reach >=12/30, while CMI,
CSIR-NET, IME and ITA all yield normally at that cutoff. Use --exam-threshold
to relax the one exam instead of dragging the other four down with it; each
row's `filter_regime` records the cutoff it was actually admitted under.
    python -m exam_eval.build_final_set --apply --jee-subject all
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import config, data

DATASETS_DIR = config.BASE_DIR.parent / "datasets"
JEE_MATH_CSV = DATASETS_DIR / "jee_hard_questions_math.csv"
JEE_ALL_CSV = DATASETS_DIR / "jee_hard_questions.csv"

OUT_CSV = DATASETS_DIR / "fullape_final_eval_set.csv"
OUT_JSONL = DATASETS_DIR / "fullape_final_eval_set.jsonl"

COLUMNS = [
    "uid", "source", "exam", "question_id", "year", "paper",
    "subject", "language", "question_type", "answer_format", "correct_answer",
    "num_attempts", "num_incorrect", "num_no_answer", "failure_rate",
    "judged_against", "filter_regime", "image_ref",
]


# Sections that are not the exam's own subject, keyed by exam. CSIR-NET's Part
# A (questions 1-20) is a General Aptitude section shared across every CSIR
# subject paper -- data interpretation, spatial reasoning, elementary physics --
# and it is NOT mathematics, even though every record in the paper carries
# `subject: Mathematics`.
#
# It mattered: 10 of the 40 CSIR rows in the shipped manifest came from Part A,
# including a Torricelli drainage-curve question, a rolling-ring diagram, and a
# pie-chart market-share question. Because Part A is single-correct and easy to
# fail for reasons unrelated to mathematics, it was also over-represented among
# the SingleLetter rows -- 10 of 14 -- so the mathematics half of that slice was
# effectively 4 questions.
NON_SUBJECT_SECTIONS = {
    "csir_net": lambda q: int(q.question_number) <= 20,   # Part A, General Aptitude
}


def _is_non_subject(q) -> bool:
    pred = NON_SUBJECT_SECTIONS.get(q.exam)
    try:
        return bool(pred and pred(q))
    except (TypeError, ValueError):
        return False


def load_exam_eval(run_tag: str, threshold: int,
                   exam_thresholds: "dict[str, int] | None" = None,
                   drop_non_subject: bool = False,
                   exam_targets: "dict[str, int] | None" = None) -> "tuple[list[dict], dict]":
    """Per-question attempt tallies from the exam_eval results tree, joined
    against the LIVE annotations for each question's metadata.

    `threshold` is the default cutoff; `exam_thresholds` overrides it for named
    exams. The override exists because the five exam_eval exams do not share a
    difficulty scale even though they share a screening panel: on TMUA the panel
    scores 93.7% and only 6 of 200 questions reach >=12/30, while the other four
    exams yield normally at that same cutoff. Relaxing the global threshold to
    fix TMUA would silently re-open CMI, CSIR-NET, IME and ITA as well, changing
    result sets that nobody asked to change.

    The split matters. The results tree is the only source for how often a
    question was answered wrongly, but every result cell also carries a
    frozen copy of the question metadata as it stood when that cell was
    written -- possibly months and several annotation corrections ago.
    Reading answer_format / correct_answer / question_type from there means
    a fix made in exam_annotator never reaches the manifest, and the
    manifest silently keeps grading against a stale key.

    So: tallies from `results/`, metadata from `data.load_all()`, joined on
    question id. `data.load_all` also applies the two exclusions this
    manifest should always honour and the results tree cannot express --
    `is_proof` records and records whose `correct_answer` is still empty --
    so a question corrected into either state drops out of the corpus here
    rather than sitting in it ungradeable.
    """
    root = config.RESULTS_DIR / run_tag
    att: "dict[str, list[str]]" = defaultdict(list)
    for f in root.rglob("*.json"):
        if f.name == "aggregate.json":
            continue
        try:
            d = config.load_json(f)
        except Exception:
            continue
        if "scoring" not in d or "question" not in d:
            continue
        qid = d["_meta"]["question_id"]
        att[qid].append(d["scoring"]["status"] if d["call"].get("ok") else "api_error")

    live = {q.id: q for q in data.load_all(config.SUPPORTED_EXAMS)}

    rows = []
    stats = Counter()
    for qid, statuses in att.items():
        q = live.get(qid)
        if q is None:
            # Attempted at some point, but the annotation is now a proof, has
            # no sourced answer, or has lost its image. Not gradeable -> not
            # in the corpus. Counted so the drop is visible, not silent.
            stats[("dropped_not_in_annotations", "-")] += 1
            continue
        if drop_non_subject and _is_non_subject(q):
            stats[("dropped_non_subject", q.exam)] += 1
            continue
        n = len(statuses)
        wrong = sum(1 for s in statuses if s != "correct")
        thr = (exam_thresholds or {}).get(q.exam, threshold)
        stats[("total", q.exam)] += 1
        stats[("cutoff", q.exam)] = thr
        if wrong < thr:
            continue
        stats[("hard", q.exam)] += 1
        rows.append({
            "_question_number": str(q.question_number),   # selection only; not a manifest column
            "uid": f"exam_eval:{qid}",
            "source": "exam_eval",
            "exam": q.exam,
            "question_id": qid,
            "year": q.year,
            "paper": q.paper,
            "subject": "Mathematics",
            "language": q.language,
            "question_type": q.question_type,
            "answer_format": q.answer_format,
            "correct_answer": q.correct_answer,
            "num_attempts": n,
            "num_incorrect": wrong,
            "num_no_answer": sum(1 for s in statuses if s == "no_answer"),
            "failure_rate": round(wrong / n, 4) if n else 0.0,
            "judged_against": "gemma-4-31b,nemotron-3-nano-omni-30b,qwen-3-6-27b",
            # Records the cutoff THIS exam was actually selected at, not the
            # global default -- otherwise a row admitted under a per-exam
            # override would misreport its own provenance.
            "filter_regime": f"3 OSS models x 10 runs; cutoff >={thr}/30",
            "image_ref": f"mathtypes_v0.2.0/annotations/{q.exam}/{q.paper}/images/{qid}.png",
        })

    if exam_targets:
        rows = _apply_targets(rows, exam_targets, threshold, stats)
    for r in rows:
        r.pop("_question_number", None)
    return rows, stats


def _apply_targets(rows: "list[dict]", exam_targets: "dict[str, int]",
                   strict_threshold: int, stats: Counter) -> "list[dict]":
    """Keep only the N hardest rows for each exam named in `exam_targets`.

    The point of pairing this with a RELAXED cutoff: lowering an exam's
    threshold re-opens far more questions than the set should grow by (CSIR at
    >=10/30 yields 59 mathematics questions against a set of 40), so the cutoff
    alone cannot express "drop the 10 that shouldn't be here and replace them
    with the 10 hardest that should". The target does, and because the ranking
    is by failure count the rows already in the set at the stricter cutoff all
    outrank the newly-admitted ones -- so this ADDS, it does not reshuffle.

    Ties break on question_id, so the selection is deterministic and a rebuild
    reproduces the same manifest.

    One exclusion, applied ONLY to the tier the relaxation newly admits (rows
    below `strict_threshold`): a question whose own translation is already kept
    is skipped. These papers print every question twice, once per language,
    under consecutive ids and the same question_number, so without this the
    relaxed cutoff spends its new slots re-admitting questions the set already
    holds in the other language -- same mathematics, correlated errors, no new
    information.

    It is deliberately NOT applied to rows that qualified under the strict
    cutoff. Those are the set as it already stood; de-duplicating them is a
    real change to the corpus (it would evict 6 CSIR rows) and a separate
    decision from how the set is topped up, so this function leaves them be.
    """
    out, by_exam = [], defaultdict(list)
    for r in rows:
        (by_exam[r["exam"]] if r["exam"] in exam_targets else out).append(r)

    for exam, cand in by_exam.items():
        target = exam_targets[exam]
        cand.sort(key=lambda r: (-int(r["num_incorrect"]), r["question_id"]))
        kept, seen_questions = [], set()
        for r in cand:
            if len(kept) >= target:
                break
            twin = (r["paper"], r.get("_question_number", r["question_id"]))
            newly_admitted = int(r["num_incorrect"]) < strict_threshold
            if newly_admitted and twin in seen_questions:
                stats[("skipped_translation_twin", exam)] += 1
                continue
            seen_questions.add(twin)
            kept.append(r)
        stats[("target", exam)] = target
        stats[("target_pool", exam)] = len(cand)
        out.extend(kept)
    return out


def load_jee(subject: str) -> "list[dict]":
    path = JEE_MATH_CSV if subject == "math" else JEE_ALL_CSV
    if not path.exists():
        print(f"  WARNING: {path} not found -- skipping JEE")
        return []
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        wrong = int(r["num_incorrect"])
        rows.append({
            "uid": f"jee_advanced:{r['image_filename']}",
            "source": "jee_advanced",
            "exam": "jee_advanced",
            "question_id": r.get("question_id", ""),
            "year": r.get("year", ""),
            "paper": r.get("paper", ""),
            "subject": r.get("subject", ""),
            "language": r.get("language", ""),
            "question_type": r.get("question_type", ""),
            "answer_format": "",
            "correct_answer": r.get("correct_answer", ""),
            "num_attempts": 5,
            "num_incorrect": wrong,
            "num_no_answer": "",
            "failure_rate": round(wrong / 5, 4),
            "judged_against": r.get("model", "gpt-5"),
            "filter_regime": "GPT-5 x 5 runs; cutoff >=3/5",
            "image_ref": f"Multilingual Dataset/final_dataset/images/{r['image_filename']}",
        })
    return rows


def main():
    ap = argparse.ArgumentParser(description="Build the Full-APE final evaluation set")
    ap.add_argument("--run-tag", default="hard-subset")
    ap.add_argument("--threshold", type=int, default=12,
                     help="exam_eval cutoff: minimum num_incorrect out of 30 (default: 12)")
    ap.add_argument("--exam-threshold", action="append", default=[], metavar="EXAM=N",
                     help="per-exam cutoff override, e.g. --exam-threshold oxford_tmua=9. "
                          "Repeatable. Any exam not named here keeps --threshold. Use this "
                          "rather than lowering --threshold when only one exam needs relaxing: "
                          "--threshold is global and would re-open every other exam too.")
    ap.add_argument("--min-failure-rate", type=float, default=None,
                     help="additionally drop ANY row (all sources) below this failure rate -- "
                          "the only way to get a difficulty-comparable pool across sources")
    ap.add_argument("--jee-subject", choices=["math", "all"], default="math",
                     help="'math' uses jee_hard_questions_math.csv (default, consistent with the "
                          "math-only scope of every other exam here); 'all' pulls in physics/chemistry too")
    ap.add_argument("--drop-non-subject", action="store_true",
                     help="drop sections that are not the exam's own subject -- today that is "
                          "CSIR-NET Part A (questions 1-20), a General Aptitude section shared "
                          "across every CSIR subject paper. Those records still say "
                          "'subject: Mathematics', so nothing else filters them out.")
    ap.add_argument("--exam-target", action="append", default=[], metavar="EXAM=N",
                     help="cap an exam at its N hardest qualifying questions, ranked by "
                          "num_incorrect. Pair with a RELAXED --exam-threshold to replace "
                          "dropped rows: the cutoff decides what is eligible, the target decides "
                          "how many are taken. Skips a question whose own translation is already "
                          "selected. Repeatable.")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    apply = args.apply and not args.dry_run

    exam_thresholds: "dict[str, int]" = {}
    for spec in args.exam_threshold:
        if "=" not in spec:
            raise SystemExit(f"--exam-threshold expects EXAM=N, got {spec!r}")
        exam, _, val = spec.partition("=")
        exam = exam.strip()
        if exam not in config.SUPPORTED_EXAMS:
            raise SystemExit(f"--exam-threshold: unknown exam {exam!r}. "
                             f"Known: {config.SUPPORTED_EXAMS}")
        try:
            exam_thresholds[exam] = int(val)
        except ValueError:
            raise SystemExit(f"--exam-threshold: {val!r} is not an integer")

    exam_targets: "dict[str, int]" = {}
    for spec in args.exam_target:
        if "=" not in spec:
            raise SystemExit(f"--exam-target expects EXAM=N, got {spec!r}")
        exam, _, val = spec.partition("=")
        exam = exam.strip()
        if exam not in config.SUPPORTED_EXAMS:
            raise SystemExit(f"--exam-target: unknown exam {exam!r}. "
                             f"Known: {config.SUPPORTED_EXAMS}")
        try:
            exam_targets[exam] = int(val)
        except ValueError:
            raise SystemExit(f"--exam-target: {val!r} is not an integer")

    print(f"exam_eval run-tag : {args.run_tag}  (default cutoff >={args.threshold}/30)")
    for e, t in sorted(exam_thresholds.items()):
        print(f"  override        : {e} >= {t}/30")
    for e, t in sorted(exam_targets.items()):
        print(f"  target          : {e} = {t} hardest")
    if args.drop_non_subject:
        print("  drop-non-subject: on (CSIR-NET Part A / General Aptitude excluded)")
    print(f"JEE subject scope : {args.jee_subject}")
    ee_rows, stats = load_exam_eval(args.run_tag, args.threshold, exam_thresholds,
                                     drop_non_subject=args.drop_non_subject,
                                     exam_targets=exam_targets)
    jee_rows = load_jee(args.jee_subject)
    rows = ee_rows + jee_rows

    if args.min_failure_rate is not None:
        before = len(rows)
        rows = [r for r in rows if float(r["failure_rate"]) >= args.min_failure_rate]
        print(f"min-failure-rate {args.min_failure_rate}: dropped {before - len(rows)} row(s)")

    print()
    print("=== exam_eval yield by exam ===")
    exams = sorted({e for k, e in stats if k == "total"})
    kept_by_exam = Counter(r["exam"] for r in ee_rows)
    for e in exams:
        t, h = stats[("total", e)], stats[("hard", e)]
        cut = stats[("cutoff", e)]
        mark = "  <- override" if e in exam_thresholds else ""
        if e in exam_targets:
            mark += f"  -> target {stats[('target', e)]} of {stats[('target_pool', e)]} eligible"
        print(f"  {e:24s} {kept_by_exam[e]:4d} / {t:4d}  (qualified {h}, "
              f"{100*h/t:5.1f}%)   cutoff >={cut}/30{mark}")
        if stats[("dropped_non_subject", e)]:
            print(f"  {'':24s}      dropped {stats[('dropped_non_subject', e)]} non-subject "
                  f"question(s) before thresholding")
        if stats[("skipped_translation_twin", e)]:
            print(f"  {'':24s}      skipped {stats[('skipped_translation_twin', e)]} translation "
                  f"twin(s) while filling the target")
    print(f"  {'exam_eval subtotal':24s} {len(ee_rows):4d}")
    print()
    print("=== final set composition ===")
    by_src = Counter(r["source"] for r in rows)
    for s, n in sorted(by_src.items()):
        print(f"  {s:16s} {n:4d}")
    print(f"  {'TOTAL':16s} {len(rows):4d}")
    print()
    fr = Counter()
    for r in rows:
        f = float(r["failure_rate"])
        fr[">=0.8" if f >= .8 else ">=0.6" if f >= .6 else ">=0.4" if f >= .4 else ">=0.2" if f >= .2 else "<0.2"] += 1
    print("failure-rate distribution (comparable across sources):")
    for k in (">=0.8", ">=0.6", ">=0.4", ">=0.2", "<0.2"):
        if fr[k]:
            print(f"  {k:6s} {fr[k]:4d}")

    if not apply:
        print("\nDRY RUN -- nothing written. Re-run with --apply.")
        return

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(rows)} row(s):\n  {OUT_CSV}\n  {OUT_JSONL}")


if __name__ == "__main__":
    main()
