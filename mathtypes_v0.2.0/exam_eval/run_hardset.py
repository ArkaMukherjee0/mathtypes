"""Evaluate models against the assembled MathTypes hard set
(datasets/mathtypes_hard_set.csv) -- the "where do we stand" baseline.

Distinct from run_eval.py, which sweeps whole annotated exams. This reads
the finished hard-set manifest instead, so it spans both provenances
(the five exam_eval exams, JEE Advanced) in one run. SAT was a third
provenance here until it was dropped (too easy relative to the other two --
see build_final_set.py's docstring); `resolve_rows` no longer special-cases
a "sat" source at all, so a stray sat-sourced row in an old manifest is
reported as an unknown source and skipped rather than silently handled.

Image resolution differs per source, since the two corpora live in
different trees:
    exam_eval     mathtypes_v0.2.0/annotations/<exam>/<paper>/images/<id>.png
    jee_advanced  <JEE_IMAGES_ROOT>/<image_filename>
Rows whose image cannot be resolved are reported and skipped rather than
silently dropped -- an unresolvable row is a broken manifest entry, not a
zero score.

Results land in their own tree so they never mix with run_eval's:
    exam_eval/results_hardset/<run_tag>/<model>/run_<n>/<source>/<uid>.json

Usage (from mathtypes_v0.2.0/):
    python -m exam_eval.run_hardset --dry-run
    python -m exam_eval.run_hardset --runs 5
    python -m exam_eval.run_hardset --runs 5 --min-failure-rate 0.6
    python -m exam_eval.run_hardset --sources exam_eval --models gemma-4-31b
    python -m exam_eval.run_hardset --aggregate
"""

from __future__ import annotations

import argparse
import csv
import math
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from . import config, keys as keys_mod, llm, prompts, scoring

MANIFEST = config.BASE_DIR.parent / "datasets" / "mathtypes_hard_set.csv"
RESULTS_DIR = Path(__file__).resolve().parent / "results_hardset"
REPO_ROOT = config.BASE_DIR.parent

# JEE page-crops live outside this repo, spread across several generations
# of the annotation pipeline and nested by year/paper/subject -- so resolve
# by filename against a recursive index over all of them rather than
# assuming one flat directory. Override/extend with --jee-images.
import os as _os
_MMJEE = Path(_os.environ.get("MMJEE_DATASET_ROOT", Path(__file__).resolve().parents[2] / "data" / "mmjee_eval" / "final_dataset"))
DEFAULT_JEE_IMAGE_ROOTS = [
    _MMJEE / "images",
    _MMJEE.parent / "question_images",
    _MMJEE.parent / "v1" / "question_images",
]


def _build_jee_index(roots: "list[Path]") -> "dict[str, Path]":
    idx: "dict[str, Path]" = {}
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*.png"):
            idx.setdefault(p.name, p)  # first root wins
    return idx

_print_lock = threading.Lock()


def _log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


@dataclass
class HardQuestion:
    uid: str
    source: str
    exam: str
    question_id: str
    subject: str
    language: str
    question_type: str
    answer_format: str
    correct_answer: str
    failure_rate: float
    image_path: Path


EXAM_ALIASES = {
    "tmua": "oxford_tmua",
    "jee": "jee_advanced",
    "jee_adv": "jee_advanced",
    "cmi": "cmi_entrance_msc_phd",
    "ime": "brazil_ime",
    "ita": "brazil_ita",
    "csir": "csir_net",
}


def manifest_exams() -> "set[str]":
    if not MANIFEST.exists():
        return set()
    return {(r.get("exam") or "").strip()
            for r in csv.DictReader(open(MANIFEST, encoding="utf-8"))
            if (r.get("exam") or "").strip()}


def resolve_exams(raw: "str | None") -> "list[str] | None":
    """`--exams` cuts across `--sources`: five of the six exams live inside the
    exam_eval source, so selecting TMUA alone is not expressible as a source
    filter — without this, reaching 6 TMUA rows means running all 127."""
    if not raw:
        return None
    known = manifest_exams()
    wanted, unknown = [], []
    for tok in (t.strip() for t in raw.split(",")):
        if not tok:
            continue
        exam = EXAM_ALIASES.get(tok.lower(), tok)
        if exam in known:
            if exam not in wanted:
                wanted.append(exam)
        else:
            unknown.append(tok)
    if unknown:
        raise SystemExit(
            f"unknown exam(s): {', '.join(unknown)}\n"
            f"known: {', '.join(sorted(known))}\n"
            f"aliases: {', '.join(f'{k}->{v}' for k, v in EXAM_ALIASES.items())}"
        )
    return wanted


def resolve_rows(jee_roots: "list[Path]", sources: "list[str] | None",
                  min_failure_rate: "float | None",
                  exams: "list[str] | None" = None) -> "tuple[list[HardQuestion], Counter]":
    if not MANIFEST.exists():
        raise SystemExit(f"manifest not found: {MANIFEST}\nRun `python -m exam_eval.build_final_set --apply` first.")
    jee_index = _build_jee_index(jee_roots)
    out, skipped = [], Counter()
    for r in csv.DictReader(open(MANIFEST, encoding="utf-8")):
        if sources and r["source"] not in sources:
            continue
        if exams and r.get("exam") not in exams:
            continue
        if min_failure_rate is not None and float(r["failure_rate"]) < min_failure_rate:
            skipped["below min-failure-rate"] += 1
            continue
        if r["source"] == "exam_eval":
            img = REPO_ROOT / r["image_ref"]
        elif r["source"] == "jee_advanced":
            img = jee_index.get(Path(r["image_ref"]).name, Path("/nonexistent"))
        else:
            skipped[f"unknown source ({r['source']})"] += 1
            continue
        if not img.exists():
            skipped[f"image missing ({r['source']})"] += 1
            continue
        out.append(HardQuestion(
            uid=r["uid"], source=r["source"], exam=r["exam"], question_id=r["question_id"],
            subject=r.get("subject", ""), language=r.get("language") or "English",
            question_type=r.get("question_type", ""), answer_format=r.get("answer_format", ""),
            correct_answer=r["correct_answer"], failure_rate=float(r["failure_rate"]),
            image_path=img,
        ))
    return out, skipped


def is_api_failure(path: Path) -> bool:
    """True if this stored cell records a failed API call rather than a real
    model answer.

    Resume here is by file EXISTENCE, which cannot tell "the model answered and
    got it wrong" from "the call died and we wrote the corpse". A run that
    failed every call therefore reports "cells to run: 0" and is permanently
    stuck -- every question scored 0 with no way to retry short of deleting
    files by hand. --fix is the way out.

    A cell counts as failed only on call.ok == False. A successful call whose
    answer was wrong, unparseable, or absent (scoring.status == "no_answer")
    is a real result and is never retried: re-rolling those would be sampling
    until the model got lucky and would bias every number this eval produces.
    """
    try:
        d = config.load_json(path)
    except Exception:
        return True  # unreadable/truncated JSON is debris, not a result
    return not (d.get("call", {}) or {}).get("ok", True)


def scan_api_failures(run_tag: str, model_slugs: "list[str]",
                      run_indices: "list[int]", qs: "list[HardQuestion]"):
    """(list of (q, model_slug, run_index) to retry, Counter of error text)."""
    failed, reasons = [], Counter()
    for ri in run_indices:
        for slug in model_slugs:
            for q in qs:
                path = result_path(run_tag, slug, ri, q)
                if path.exists() and is_api_failure(path):
                    failed.append((q, slug, ri))
                    try:
                        err = (config.load_json(path).get("call", {}) or {}).get("error")
                    except Exception:
                        err = "unreadable result.json"
                    reasons[str(err)[:110]] += 1
    return failed, reasons


def result_path(run_tag: str, model_slug: str, run_index: int, q: HardQuestion) -> Path:
    safe = q.uid.replace(":", "__").replace("/", "_")
    return RESULTS_DIR / run_tag / model_slug / f"run_{run_index}" / q.source / f"{safe}.json"


def run_one(q: HardQuestion, model: config.ModelSpec, run_tag: str, run_index: int,
             pool: keys_mod.KeyPool) -> dict:
    api_key = pool.acquire()
    t0 = time.time()
    try:
        title = f"{q.exam} ({q.subject})" if q.subject else q.exam
        prompt_text = prompts.build_question_prompt(title, q.question_type, q.answer_format, q.language)
        result = llm.call_llm(model, [llm.build_user_message(prompt_text, q.image_path)], api_key)
    finally:
        pool.release(api_key)

    # Resolved, never raw: the 35 jee_advanced rows carry an empty
    # answer_format and every method must read that the same way. See
    # exam_eval/scoring.py's ANSWER-FORMAT RESOLUTION block. Resolved before
    # the branch because the record below needs it on API errors too.
    fmt = scoring.resolve_answer_format(q.answer_format, q.question_type)
    if result.ok:
        score = scoring.score_response(result.content, q.correct_answer, fmt, 1.0, 0.0)
    else:
        score = {"status": "api_error", "extracted_answer": None, "is_correct": False, "score": 0.0}

    rec = {
        "_meta": {
            "fingerprint": config.fingerprint_for(model.litellm_id), "run_tag": run_tag,
            "run_index": run_index, "model_slug": model.slug, "litellm_id": model.litellm_id,
            "uid": q.uid, "ts": time.time(), "wall_s": round(time.time() - t0, 3),
        },
        "question": {
            "uid": q.uid, "source": q.source, "exam": q.exam, "question_id": q.question_id,
            "subject": q.subject, "language": q.language, "question_type": q.question_type,
            "answer_format": q.answer_format, "graded_as_format": fmt,
            "format_policy": scoring.format_policy(),
            "correct_answer": q.correct_answer,
            "prior_failure_rate": q.failure_rate,
        },
        "call": {
            "ok": result.ok, "error": result.error, "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens, "latency_s": round(result.latency_s, 3),
            "raw_finish_reason": result.raw_finish_reason,
        },
        "response_text": result.content,
        "scoring": score,
    }
    config.save_json_atomic(result_path(run_tag, model.slug, run_index, q), rec)
    return rec


def aggregate(run_tag: str) -> None:
    root = RESULTS_DIR / run_tag
    if not root.exists():
        print(f"no results at {root}")
        return
    by_model: "dict[str, Counter]" = defaultdict(Counter)
    by_model_exam: "dict[tuple, Counter]" = defaultdict(Counter)
    by_model_run: "dict[tuple, Counter]" = defaultdict(Counter)
    for f in root.rglob("*.json"):
        try:
            d = config.load_json(f)
        except Exception:
            continue
        if "scoring" not in d:
            continue
        m = d["_meta"]["model_slug"]
        st = d["scoring"]["status"] if d["call"].get("ok") else "api_error"
        by_model[m][st] += 1
        by_model[m]["n"] += 1
        k = (m, d["question"]["exam"])
        by_model_exam[k][st] += 1
        by_model_exam[k]["n"] += 1
        rk = (m, d["_meta"].get("run_index", 1))
        by_model_run[rk][st] += 1
        by_model_run[rk]["n"] += 1

    def line(key, c):
        n, corr = c["n"], c["correct"]
        scored = n - c["api_error"]
        att = corr + c["incorrect"]
        print(f"{key:44s} {n:5d} {corr:8d} {c['incorrect']:6d} {c['no_answer']:7d} {c['api_error']:4d} "
              f"{(100*corr/scored if scored else 0):8.1f}% {(100*corr/att if att else 0):8.1f}%")

    hdr = f"{'key':44s} {'n':>5s} {'correct':>8s} {'wrong':>6s} {'no_ans':>7s} {'err':>4s} {'acc(all)':>9s} {'acc(att)':>9s}"
    print("\n=== HARD SET: overall by model ===")
    print(hdr); print("-" * len(hdr))
    for m in sorted(by_model):
        line(m, by_model[m])
    print("\n=== HARD SET: by model x exam ===")
    print(hdr); print("-" * len(hdr))
    for k in sorted(by_model_exam):
        line(f"{k[0]} / {k[1]}", by_model_exam[k])

    print("\n=== cross-run spread ===")
    for m in sorted(by_model):
        accs = []
        for (mm, ri), c in sorted(by_model_run.items()):
            if mm != m:
                continue
            scored = c["n"] - c["api_error"]
            accs.append(c["correct"] / scored if scored else 0.0)
        if not accs:
            continue
        mean = sum(accs) / len(accs)
        std = math.sqrt(sum((a - mean) ** 2 for a in accs) / len(accs))
        print(f"  {m:44s} runs={len(accs)}  mean={mean*100:5.1f}%  std={std*100:4.1f}%")


def main():
    ap = argparse.ArgumentParser(description="Evaluate models on the assembled MathTypes hard set")
    ap.add_argument("--models", default=",".join(config.DEFAULT_MODEL_SLUGS))
    ap.add_argument("--api", choices=["openrouter", "gemini"], default=None,
                     help="reroute Gemma/Gemini-family models (e.g. gemma-4-31b) through "
                          "this serving path instead of their registered default -- "
                          "gemini/<id>-it (Gemini API) or openrouter/google/<id>-it "
                          "(OpenRouter). Non-Gemma/Gemini models are unaffected, except "
                          "config.EXPLICIT_ROUTES entries (gemini-3.1-pro -> OpenRouter).")
    ap.add_argument("--sources", default=None, help="comma-separated: exam_eval,jee_advanced")
    ap.add_argument("--exams", default=None,
                     help='comma-separated exam filter, e.g. "jee_advanced,oxford_tmua". Cuts '
                          "across --sources (five exams live inside exam_eval). "
                          "Aliases: tmua, jee, cmi, ime, ita, csir.")
    ap.add_argument("--min-failure-rate", type=float, default=None,
                     help="only questions at/above this prior failure rate (comparable across sources)")
    ap.add_argument("--run-tag", default="hardset-v1")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--run-index", type=int, default=None)
    ap.add_argument("--jee-images", default=None,
                     help="comma-separated roots to search recursively for JEE page crops "
                          f"(default: {[str(p) for p in DEFAULT_JEE_IMAGE_ROOTS]})")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fix", action="store_true",
                     help="delete and retry only the cells whose stored result was a "
                          "failed API call (call.ok == false), then continue as normal. "
                          "Wrong/unparseable/no-answer results are real results and are "
                          "never retried. Use when a run reports 'cells to run: 0' but "
                          "the results are full of errors. Pair with --dry-run to see "
                          "what would be retried without deleting anything.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--aggregate", action="store_true", help="summarize existing results and exit")
    ap.add_argument("--retry-failed", type=int, default=3)
    ap.add_argument("--retry-delay", type=float, default=10.0)
    args = ap.parse_args()

    if args.aggregate:
        aggregate(args.run_tag)
        return

    model_slugs = [s.strip() for s in args.models.split(",") if s.strip()]
    for s in model_slugs:
        if s not in config.MODELS:
            raise SystemExit(f"unknown model '{s}'. Known: {list(config.MODELS)}")
    models = config.resolve_model_specs(model_slugs, args.api)
    if args.api:
        rerouted = {s: m.litellm_id for s, m in models.items()
                    if m.litellm_id != config.MODELS[s].litellm_id}
        if rerouted:
            print(f"--api {args.api}: rerouted {rerouted}")
        else:
            print(f"--api {args.api}: no Gemma/Gemini model among {model_slugs}; no effect")
    sources = [s.strip() for s in args.sources.split(",") if s.strip()] if args.sources else None
    run_indices = [args.run_index] if args.run_index is not None else list(range(1, args.runs + 1))

    jee_roots = ([Path(p.strip()) for p in args.jee_images.split(",") if p.strip()]
                 if args.jee_images else DEFAULT_JEE_IMAGE_ROOTS)
    exams = resolve_exams(getattr(args, "exams", None))
    qs, skipped = resolve_rows(jee_roots, sources, args.min_failure_rate, exams)
    print(f"hard set: {len(qs)} question(s) resolved from {MANIFEST.name}")
    for k, v in skipped.most_common():
        print(f"  skipped {v:4d}  {k}")
    print("  by source:", dict(Counter(q.source for q in qs)))
    print("  by exam  :", dict(Counter(q.exam for q in qs)))

    # --fix first: these cells exist on disk, so the existence check below would
    # skip them. Deleting them is what puts them back into `todo`.
    if args.fix:
        failed, reasons = scan_api_failures(args.run_tag, model_slugs, run_indices, qs)
        if not failed:
            print("\n--fix: no failed API calls found; nothing to retry.")
        else:
            print(f"\n--fix: {len(failed)} cell(s) recorded a failed API call:")
            for err, n in reasons.most_common(10):
                print(f"  {n:>5}  {err}")
            by_model = Counter(slug for _, slug, _ in failed)
            print("  by model:", dict(by_model))
            if args.dry_run:
                print("  --dry-run: nothing deleted, nothing called.")
            else:
                for q, slug, ri in failed:
                    result_path(args.run_tag, slug, ri, q).unlink(missing_ok=True)
                print(f"  deleted {len(failed)} failed cell(s); they are queued below.")

    todo = []
    for ri in run_indices:
        for slug in model_slugs:
            for q in qs:
                p = result_path(args.run_tag, slug, ri, q)
                if not p.exists():
                    todo.append((q, models[slug], ri))
    if args.limit:
        todo = todo[:args.limit]
    print(f"\ncells to run: {len(todo)}  "
          f"({len(qs)*len(model_slugs)*len(run_indices) - len(todo)} already done)")

    if args.dry_run:
        print("\nDRY RUN -- no API calls. Re-run without --dry-run to execute.")
        return
    if not todo:
        aggregate(args.run_tag)
        return

    def execute(batch):
        by_provider = defaultdict(list)
        for item in batch:
            by_provider[item[1].provider].append(item)
        pools = keys_mod.build_pools(set(by_provider))
        failed, done, total = [], 0, len(batch)
        lock = threading.Lock()
        execs = {p: ThreadPoolExecutor(max_workers=pools[p].size) for p in by_provider}
        try:
            futs = {}
            for p, items in by_provider.items():
                for q, model, ri in items:
                    futs[execs[p].submit(run_one, q, model, args.run_tag, ri, pools[p])] = (q, model, ri)
            for fut in as_completed(futs):
                q, model, ri = futs[fut]
                with lock:
                    done += 1
                    n = done
                try:
                    rec = fut.result()
                    ok = rec["call"]["ok"]
                    tag = rec["scoring"]["status"] if ok else f"API_ERROR ({rec['call']['error']})"
                    _log(f"[{n}/{total}] run_{ri} {model.slug:16s} {q.exam:22s} {q.uid[:40]:40s} {tag}")
                    if not ok:
                        failed.append((q, model, ri))
                except Exception as e:
                    _log(f"[{n}/{total}] {model.slug:16s} {q.uid[:40]:40s} EXCEPTION: {e}")
                    failed.append((q, model, ri))
        finally:
            for e in execs.values():
                e.shutdown(wait=True)
        return failed

    failed = execute(todo)
    for attempt in range(1, args.retry_failed + 1):
        if not failed:
            break
        _log(f"\n--- retry {attempt}/{args.retry_failed}: {len(failed)} API-error cell(s); waiting {args.retry_delay:.0f}s ---")
        time.sleep(args.retry_delay)
        failed = execute(failed)
    if failed:
        _log(f"\n{len(failed)} cell(s) still failing after {args.retry_failed} retries.")

    aggregate(args.run_tag)


if __name__ == "__main__":
    main()
