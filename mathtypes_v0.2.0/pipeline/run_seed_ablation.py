"""Seed sensitivity: how much of MathTypes-Core does the loop rediscover?

THE QUESTION
------------
Section 4.2 publishes the starting vocabulary precisely because that is where a
reader should look for circularity. The claim made there is not that the seed is
optimal -- it is that the loop is not sensitive to it. Nothing measures that.

So: bootstrap one exam family from the escape hatches alone and run the same
induction loop, with the same annotator and the same reviewer, over the same
problems. Then ask how much of MathTypes-Core comes back.

If most of the core reappears, the core is a property of the mathematics and
the published seed is a convenience. If little of it does, the shipped registry
is substantially an artefact of where induction was started, and section 4.2's
claim has to be withdrawn rather than qualified.

WHY THE PRODUCTION MODELS, WHICH IS WHAT SETS THE PRICE
-------------------------------------------------------
The empty-seed arm must use the SAME annotator and reviewer as the production
run. Substituting something cheaper confounds seed with model, and the whole
point is to hold everything but the seed fixed. So the cheapest valid
configuration is the production pair on the smallest corpus, not the cheapest
model anywhere.

Oxford TMUA is that corpus: 4 training papers, no proof questions, and 71
problems already annotated under the real seed -- which is the control arm,
already paid for. `--dry-run` prices the run from the measured per-problem cost
of the real TMUA run rather than from the pilot's, which was lower and is
stale.

ISOLATION
---------
An induction run mutates state, and this one must not touch the production
registry, the production annotations, or the production ledger. Three
redirections, all asserted before a single call is made:

  - its own registry file (`--registry`, default `registries/ablation_seed/
    <family>_emptyseed.json`), written fresh from `--seed-types`;
  - its own SQLite state (`--db`), so `problems` rows for problems that are
    already DONE in production do not collide, and its spend is separable;
  - its own annotation output root (`--out-root`), by rebinding
    `config.FINAL_ANNOTATIONS_DIR` for this process only.

`--check-isolation` proves all three point away from production and exits.

WHAT IS MEASURED
----------------
`--report` compares the induced registry against MathTypes-Core
(`split_registries.SEED_TYPE_IDS` / `SEED_THEOREM_IDS`, the 17 types and 9
theorems of section 4.2) and prints recovery two ways:

  - **by identifier** -- the strict reading, and an undercount by construction.
    Section 4.5 measured that 85% of proposed concepts were proposed by exactly
    one of seven models and that the concepts which converge are the ones with
    canonical names, which is direct evidence that identifier matching is
    partly measuring naming.
  - **by near-duplicate** -- the same lexical screen
    (`orchestrator.duplicate_warning_for_type` / `_for_theorem`) the reviewer
    is shown, run between each core entry and the induced registry. An entry
    the screen would have flagged as a duplicate of a core entry counts as
    rediscovered under a different name.

Both are reported. The gap between them is itself a result, and it is the
number section 4.5's open TODO asks for.

USAGE
-----
    # price it, touch nothing
    python -m pipeline.run_seed_ablation --family oxford_tmua --dry-run

    # confirm nothing points at production
    python -m pipeline.run_seed_ablation --family oxford_tmua --check-isolation

    # write the empty seed and run, auto-gated, resumable
    python -m pipeline.run_seed_ablation --family oxford_tmua --init
    python -m pipeline.run_seed_ablation --family oxford_tmua --run --limit 71

    # recovery table
    python -m pipeline.run_seed_ablation --family oxford_tmua --report

    # overnight, hybrid-routed (paper/ablations/HYBRID_ROUTING.md): put problems
    # FLAGGED by provider errors back in the queue, then run with the reviewer
    # falling back to OpenRouter once its Vertex patience runs out
    python -m pipeline.run_seed_ablation --requeue-provider-flags --dry-run
    python -m pipeline.run_seed_ablation --requeue-provider-flags
    python -m pipeline.run_seed_ablation --run --hybrid --deadline 08:00

PROVIDER ERRORS NEVER FLAG
--------------------------
Under --run, FLAGGED is reserved for model outcomes (verification exhausted,
review rounds not converging). A call that cannot be made leaves the problem
resumable -- PENDING if it failed while annotating, AWAITING_HUMAN if at review
-- and the run pauses a minute and carries on; three in a row stop it.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import date
from pathlib import Path

from . import config, llm, orchestrator, registry_io, split_registries, store as store_mod

ABLATION_ROOT = config.BASE_DIR / "registries" / "ablation_seed"
DEFAULT_OUT_ROOT = config.BASE_DIR / "type_annotations_ablation_seed"
DEFAULT_DB = config.BASE_DIR / "pipeline_state_ablation_seed.sqlite3"

# The empty seed. Not "no registry" -- a run with literally nothing cannot
# produce a parseable annotation, and measuring that would answer no question.
# These three are the escape hatches of section 3.3 plus the one type that
# reaches the theorem namespace, which is the floor at which the loop can still
# express a solution and therefore still propose.
DEFAULT_SEED_TYPES = ["informal_step", "translate_to_formal", "apply_theorem"]

# Measured on the real TMUA production run (pipeline_state.sqlite3, 71 DONE
# problems, flagged and pending attempts in the numerator), split by who bills
# it. The annotator stages (annotate + correct + justify, qwen3-8-max on
# OpenRouter) are priced from the ledger's cache-aware litellm_cost_usd, not
# config.MODELS' list price: correction turns resend the conversation and hit
# the prompt cache, and at list price the September ledger exceeds what
# OpenRouter actually billed ($298 vs $255). The reviewer (gemini-3-1-pro) now
# bills to Vertex and is reported separately. Workings:
# eval/jee-adv-evals/cost_estimate_ablations.py.
MEASURED_TMUA_ANNOTATOR_COST_PER_PROBLEM = 29.21 / 71   # OpenRouter, cache-aware
MEASURED_TMUA_REVIEWER_COST_PER_PROBLEM = 16.86 / 71    # Vertex, list price

# An empty seed drives the proposal rate toward 100%, so more justify and review
# calls and more correction rounds -- while SHRINKING early prompts, since the
# registry block starts near empty. A judgement, not a measurement, and stated
# as a band rather than a point.
EMPTY_SEED_SURCHARGE = (1.2, 1.5)

# Annotator calls (OpenRouter only) retry 429s and dropped connections for up
# to this long per call before giving up.
ANNOTATOR_RETRY_DEADLINE_S = 600.0
# Seed pace before this session has finished two problems (last session: ~5/h).
PRIOR_S_PER_PROBLEM = 12 * 60
_IN_PROGRESS = ("PENDING", "ANNOTATING", "CORRECTING", "AWAITING_HUMAN", "MERGING")


def registry_path_for(family: str, override: str | None = None) -> Path:
    return Path(override) if override else ABLATION_ROOT / f"{family}_emptyseed.json"


def build_empty_seed(seed_type_ids: list[str], source: dict) -> dict:
    """The empty-seed registry: those types, verbatim, and no theorems.

    Definitions are copied from the shipped registry rather than re-authored so
    that the escape hatches behave identically in both arms -- the ablation is
    on what ELSE is present, not on how `informal_step` is specified.
    """
    missing = [t for t in seed_type_ids if t not in source.get("types", {})]
    if missing:
        raise SystemExit(f"seed types not in the source registry: {missing}")
    types = {t: json.loads(json.dumps(source["types"][t])) for t in seed_type_ids}
    for typedef in types.values():
        deps = typedef.get("depends_on")
        if isinstance(deps, list) and deps != ["*"]:
            typedef["depends_on"] = [d for d in deps if d in types]
    return {
        "mathtypes_version": source.get("mathtypes_version", "0.2.0-alpha"),
        "scope": "seed_sensitivity_ablation__escape_hatches_only",
        "last_updated": date.today().isoformat(),
        "types": types,
        "categories": source.get("categories", {}),
        "annotation_schema": source.get("annotation_schema", {}),
        "known_theorems": {},
        "registry_generation": 0,
        "seed_ablation": {
            "arm": "empty_seed",
            "seed_type_ids": seed_type_ids,
            "n_theorems": 0,
            "control_arm": "the production run for this family, which started from "
                           "MathTypes-Core (17 types, 9 theorems)",
            "definitions_copied_from": "mathtypes_v0.2.0/registry.json",
        },
    }


def _assert_isolated(registry_path: Path, db_path: Path, out_root: Path, quiet=False):
    """Refuse to run if any output path is a production path.

    This is the check that has to be right. An induction run merges into
    whatever registry it is given and writes annotations wherever it is told;
    pointed at production it would silently contaminate the registry every
    result in the paper is measured against, and there is no clean undo.
    """
    production = {
        "registry": {config.REGISTRY_PATH.resolve(),
                     *(s.registry_path.resolve() for s in config.SESSIONS.values())},
        "db": {config.DB_PATH.resolve()},
        "annotations": {config.FINAL_ANNOTATIONS_DIR.resolve()},
    }
    problems = []
    if registry_path.resolve() in production["registry"]:
        problems.append(f"registry {registry_path} is a PRODUCTION registry")
    if db_path.resolve() in production["db"]:
        problems.append(f"db {db_path} is the PRODUCTION state database")
    resolved_out = out_root.resolve()
    for prod in production["annotations"]:
        if resolved_out == prod or prod in resolved_out.parents or resolved_out in prod.parents:
            problems.append(f"out-root {out_root} overlaps PRODUCTION annotations at {prod}")
    if problems:
        raise SystemExit("REFUSING -- this run is not isolated:\n  " + "\n  ".join(problems))
    if not quiet:
        print("  isolation OK")
        print(f"    registry    {registry_path}")
        print(f"    state db    {db_path}")
        print(f"    annotations {out_root}")
        print(f"    (production registry {config.REGISTRY_PATH.name}, db "
              f"{config.DB_PATH.name}, annotations {config.FINAL_ANNOTATIONS_DIR.name} "
              f"are untouched)")


def _session_for(family: str, registry_path: Path) -> config.SessionSpec:
    base = config.SESSIONS.get(family)
    if base is None:
        raise SystemExit(f"unknown family '{family}'; known: {sorted(config.SESSIONS)}")
    # dataclasses.replace on a frozen SessionSpec: same books and same queue,
    # a different registry file. Everything downstream -- the problem filter,
    # the gate scoping, the per-book output layout -- keeps working.
    from dataclasses import replace
    return replace(base, key=f"{base.key}__emptyseed", registry_path=registry_path)


# ──────────────────────────── recovery report ────────────────────────────

def control_problem_order(family: str) -> list[str]:
    """The control run's DONE problems for this family, in the order it
    processed them (created_at: the queue is strictly serial, oldest first).

    Induction is path-dependent -- each problem sees the registry the previous
    ones left -- so the empty-seed arm must see the SAME problems in the SAME
    order, or seed is confounded with problem set and order. Read-only on the
    production database."""
    import sqlite3
    books = sorted(config.SESSIONS[family].books)
    con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    try:
        rows = con.execute(
            f"SELECT problem_id FROM problems WHERE status='DONE' AND book IN "
            f"({','.join('?' * len(books))}) ORDER BY created_at ASC, rowid ASC", books).fetchall()
    finally:
        con.close()
    return [r[0] for r in rows]


def used_by_control(family: str) -> tuple[set[str], set[str]]:
    """Core-relevant usage in the control arm: every type_id cited by a step,
    and every theorem cited through apply_theorem, across the control's
    finished annotations for this family. A Core entry the control never
    needed on these problems cannot be expected back from them."""
    types, theorems = set(), set()
    for book in config.SESSIONS[family].books:
        for f in (config.FINAL_ANNOTATIONS_DIR / book).glob("*.json"):
            try:
                ann = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            for step in ann.get("solution_steps") or []:
                t = step.get("type_id")
                if t:
                    types.add(t)
                if t == "apply_theorem":
                    th = (step.get("inputs") or {}).get("theorem")
                    if th:
                        theorems.add(th)
    return types, theorems


def recovery_report(induced: dict, family: str | None = None,
                    seed_ids: list[str] | None = None) -> dict:
    core_types = list(split_registries.SEED_TYPE_IDS)
    core_theorems = list(split_registries.SEED_THEOREM_IDS)
    shipped = registry_io.load_registry(config.REGISTRY_PATH)
    # Entries handed over in the empty seed are in the induced registry by
    # construction; counting them as "recovered" puts a floor under the rate.
    given = set(seed_ids if seed_ids is not None else induced.get("seed_ablation", {})
                .get("seed_type_ids", DEFAULT_SEED_TYPES))

    by_id_types = [t for t in core_types if t in induced.get("types", {})]
    by_id_theorems = [t for t in core_theorems if t in induced.get("known_theorems", {})]

    # Name-insensitive: would the reviewer's own near-duplicate screen have
    # flagged some induced entry as a duplicate of this core entry? Run in that
    # direction (core entry as the "proposal", induced registry as the
    # incumbent) so the comparison is exactly the one the gate performs.
    near_types, near_theorems = [], []
    for type_id in core_types:
        if type_id in by_id_types:
            continue
        definition = shipped.get("types", {}).get(type_id)
        if not definition:
            continue
        proposal = {"id": type_id, "description": definition.get("description", ""),
                    "name": definition.get("name", type_id)}
        if orchestrator.duplicate_warning_for_type(proposal, induced):
            near_types.append(type_id)
    for theorem_id in core_theorems:
        if theorem_id in by_id_theorems:
            continue
        definition = shipped.get("known_theorems", {}).get(theorem_id)
        if not definition:
            continue
        proposal = {"theorem_id": theorem_id,
                    "conditions": definition.get("conditions", ""),
                    "conclusion": definition.get("conclusion", "")}
        if orchestrator.duplicate_warning_for_theorem(proposal, induced):
            near_theorems.append(theorem_id)

    recovered_t = set(by_id_types) | set(near_types)
    recovered_th = set(by_id_theorems) | set(near_theorems)

    def _rate(pool, recovered):
        pool = list(pool)
        return {"denominator": pool, "recovered": sorted(set(pool) & recovered),
                "rate": (len(set(pool) & recovered) / len(pool)) if pool else None}

    # The headline denominators. "rediscoverable": Core minus what the seed
    # handed over. "needed": additionally restricted to entries the control arm
    # actually cited on this family's problems.
    fair = {}
    if family:
        ctl_types, ctl_theorems = used_by_control(family)
        fair = {
            "given_by_seed": sorted(given & set(core_types)),
            "types_rediscoverable": _rate([t for t in core_types if t not in given], recovered_t),
            "types_needed": _rate([t for t in core_types if t not in given and t in ctl_types],
                                  recovered_t),
            "theorems_needed": _rate([t for t in core_theorems if t in ctl_theorems],
                                     recovered_th),
            "core_unused_by_control": {
                "types": [t for t in core_types if t not in ctl_types],
                "theorems": [t for t in core_theorems if t not in ctl_theorems]},
        }

    return {
        "fair": fair,
        "core": {"n_types": len(core_types), "n_theorems": len(core_theorems)},
        "induced": {"n_types": len(induced.get("types", {})),
                    "n_theorems": len(induced.get("known_theorems", {}))},
        "recovered_by_id": {
            "types": by_id_types, "theorems": by_id_theorems,
            "type_rate": len(by_id_types) / len(core_types),
            "theorem_rate": len(by_id_theorems) / len(core_theorems) if core_theorems else None,
        },
        "recovered_by_near_duplicate_only": {
            "types": near_types, "theorems": near_theorems,
        },
        "recovered_either_way": {
            "type_rate": (len(by_id_types) + len(near_types)) / len(core_types),
            "theorem_rate": ((len(by_id_theorems) + len(near_theorems)) / len(core_theorems)
                             if core_theorems else None),
        },
        "not_recovered": {
            "types": [t for t in core_types if t not in by_id_types and t not in near_types],
            "theorems": [t for t in core_theorems
                         if t not in by_id_theorems and t not in near_theorems],
        },
    }


def print_recovery(report: dict):
    print(f"\n{'=' * 74}\n  MathTypes-Core recovery from an empty seed\n{'=' * 74}")
    print(f"  induced registry: {report['induced']['n_types']} types, "
          f"{report['induced']['n_theorems']} theorems")
    print(f"  core:             {report['core']['n_types']} types, "
          f"{report['core']['n_theorems']} theorems\n")
    by_id, near, either = (report["recovered_by_id"],
                           report["recovered_by_near_duplicate_only"],
                           report["recovered_either_way"])
    print(f"  types    recovered by id {len(by_id['types']):2d}/{report['core']['n_types']} "
          f"({by_id['type_rate']:.0%})   + {len(near['types'])} by near-duplicate "
          f"-> {either['type_rate']:.0%}")
    if report["core"]["n_theorems"]:
        print(f"  theorems recovered by id {len(by_id['theorems']):2d}/{report['core']['n_theorems']} "
              f"({by_id['theorem_rate']:.0%})   + {len(near['theorems'])} by near-duplicate "
              f"-> {either['theorem_rate']:.0%}")
    print(f"\n  by id:            {', '.join(by_id['types']) or '(none)'}")
    if near["types"]:
        print(f"  renamed:          {', '.join(near['types'])}")
    print(f"  NOT recovered:    {', '.join(report['not_recovered']['types']) or '(none)'}")
    fair = report.get("fair") or {}
    if fair:
        print("\n  HEADLINE (fair denominators; either-way recovery):")
        print(f"    handed over by the seed, excluded: {', '.join(fair['given_by_seed'])}")
        for label, key in (("types, rediscoverable (Core minus seed)", "types_rediscoverable"),
                           ("types the control actually used", "types_needed"),
                           ("theorems the control actually used", "theorems_needed")):
            r = fair[key]
            rate = "n/a" if r["rate"] is None else f"{r['rate']:.0%}"
            print(f"    {label:42s} {len(r['recovered']):2d}/{len(r['denominator']):2d}  {rate}")
        unused = fair["core_unused_by_control"]
        print(f"    Core the control never used here (cannot come back): "
              f"types {unused['types'] or '-'}; theorems {unused['theorems'] or '-'}")
    print("\n  The by-id figure is a lower bound: section 4.5 found that concept overlap "
          "\n  measured on free-text identifiers scores zero for two models proposing the "
          "\n  same mathematics under different names. Report both numbers.")


# ──────────────────────── overnight routing (hybrid) ────────────────────────

_NO_VERDICT = "returned no usable verdict"
_CALL_FAILED = "LLM call failed:"


def requeue_provider_flags(store: store_mod.Store, session: config.SessionSpec,
                           dry_run: bool) -> None:
    """One-off: put problems FLAGGED by provider errors back in the queue.

      - "reviewer ... returned no usable verdict" -> AWAITING_HUMAN, resumed at
        the review stage. Their annotations are verified and stored, so the
        annotator is only called again if the reviewer rejects.
      - "LLM call failed: ..." (annotate/correct) -> PENDING from scratch:
        attempt_count and the conversation cleared.
      - anything else ("Verification still failing ...") is a result; left.

    created_at is untouched, so the queue keeps the control's order.
    """
    rows = sorted(store.list_problems(limit=100_000, books=session.books),
                  key=lambda r: r["created_at"])
    resume = [r for r in rows if r["status"] == "FLAGGED" and _NO_VERDICT in (r["error"] or "")]
    reset = [r for r in rows if r["status"] == "FLAGGED" and (r["error"] or "").startswith(_CALL_FAILED)]
    parked = [r for r in rows if r["status"] == "AWAITING_HUMAN"]
    left = [r for r in rows if r["status"] == "FLAGGED" and r not in resume and r not in reset]

    print(f"\n  {len(resume) + len(parked)} to resume at review ({len(resume)} FLAGGED "
          f"'{_NO_VERDICT}' + {len(parked)} already AWAITING_HUMAN)")
    for r in resume:
        print(f"    resume  {r['problem_id']}")
    for r in parked:
        print(f"    parked  {r['problem_id']}  (resumes as is)")
    print(f"  {len(reset)} to reset to PENDING (provider error while annotating)")
    for r in reset:
        print(f"    reset   {r['problem_id']}  {(r['error'] or '')[:90]}")
    print(f"  {len(left)} left FLAGGED (model outcome)")
    for r in left:
        print(f"    keep    {r['problem_id']}  {(r['error'] or '')[:90]}")
    if dry_run:
        print("\n  --dry-run: nothing changed.")
        return

    generation = registry_io.load_registry(session.registry_path).get("registry_generation", 0)
    for r in resume:
        store.set_status(r["problem_id"], "AWAITING_HUMAN")
        store.log_event(r["problem_id"], "requeue_provider_flag",
                        {"action": "resume_at_review", "prior_error": r["error"]})
    for r in reset:
        store.reset_problem(r["problem_id"], generation)
        store.log_event(r["problem_id"], "requeue_provider_flag",
                        {"action": "reset", "prior_error": r["error"]})
    print(f"\n  requeued {len(resume)} at review, reset {len(reset)}. Next: --run")


class SeedPace:
    """Remaining work and a projected finish for P_seed, from this session's
    own pace (the prior until it has finished two problems)."""

    def __init__(self, store: store_mod.Store, books, deadline_ts: float):
        self.store, self.books, self.deadline_ts = store, books, deadline_ts
        self.started = time.time()
        self.done = 0

    def remaining(self) -> int:
        counts = self.store.status_counts(self.books)
        return sum(counts.get(s, 0) for s in _IN_PROGRESS)

    def s_per_problem(self) -> float:
        if self.done < 2:
            return PRIOR_S_PER_PROBLEM
        return (time.time() - self.started) / self.done

    def projected_finish(self) -> float:
        return time.time() + self.remaining() * self.s_per_problem()

    def patience_s(self) -> float:
        from exam_eval import router
        return router.seed_patience_s(self.deadline_ts, self.remaining(), self.projected_finish())

    def snapshot(self, state: str = "running") -> dict:
        counts = self.store.status_counts(self.books)
        return {"done": counts.get("DONE", 0) + counts.get("FLAGGED", 0),
                "total": sum(counts.values()), "eta": self.projected_finish(),
                "deadline": self.deadline_ts, "p_seed_s": self.patience_s(), "state": state,
                "status_counts": counts}


def route_mix(store: store_mod.Store, books) -> tuple:
    """Successful calls by stage and serving route. NULL litellm_id = a row
    written before routes were recorded, i.e. the registered route."""
    placeholders = ",".join("?" for _ in books)
    with store.cursor() as cur:
        cur.execute(
            "SELECT l.stage, COALESCE(l.litellm_id, '(registered)') AS route, COUNT(*) AS n, "
            "COALESCE(SUM(l.cost_usd), 0) AS cost FROM llm_calls l JOIN problems p "
            f"ON p.problem_id = l.problem_id WHERE l.ok=1 AND p.book IN ({placeholders}) "
            "GROUP BY l.stage, route ORDER BY l.stage, n DESC", list(books))
        mix = cur.fetchall()
        cur.execute("SELECT COUNT(DISTINCT problem_id) FROM events WHERE kind='requeue_provider_flag' "
                    "AND detail_json LIKE '%resume_at_review%'")
        resumed = cur.fetchone()[0]
    return mix, resumed


def print_route_mix(store: store_mod.Store, books) -> None:
    mix, resumed = route_mix(store, books)
    print("\n  calls by serving route (successful):")
    for r in mix:
        print(f"    {r['stage']:10s} {r['route']:45s} {r['n']:4d}  ${r['cost']:.2f}")
    if resumed:
        print(f"\n  footnote: {resumed} problem(s) were requeued at the review stage after a "
              "provider error. They were\n  reviewed against a registry that had grown since "
              "they were annotated, so their proposals\n  were screened against later entries "
              "than a strictly serial run would have shown them.")


# ──────────────────────────────── main ────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", default="oxford_tmua",
                    help=f"exam family to bootstrap. Known: {sorted(config.SESSIONS)}")
    ap.add_argument("--registry", default=None, help="empty-seed registry path")
    ap.add_argument("--db", default=str(DEFAULT_DB), help="isolated SQLite state")
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT),
                    help="isolated annotation output root")
    ap.add_argument("--seed-types", default=",".join(DEFAULT_SEED_TYPES),
                    help="comma-separated type ids for the empty seed")
    ap.add_argument("--annotator", default=config.PRODUCTION_ANNOTATOR_SLUG,
                    help="MUST be the production annotator, or this measures model, not seed")
    ap.add_argument("--reviewer", default=config.PRODUCTION_REVIEWER_SLUG)
    ap.add_argument("--limit", type=int, default=0, help="problems to process (0 = all pending)")
    ap.add_argument("--init", action="store_true", help="write the empty seed and enqueue")
    ap.add_argument("--run", action="store_true", help="process problems, auto-gated")
    ap.add_argument("--report", action="store_true", help="MathTypes-Core recovery table")
    ap.add_argument("--check-isolation", action="store_true",
                    help="prove no output path is a production path, then exit")
    ap.add_argument("--dry-run", action="store_true", help="price the run and stop")
    ap.add_argument("--unpaired", action="store_true",
                    help="enqueue every training problem of the family in corpus order, instead "
                         "of exactly the control's DONE problems in the control's order")
    ap.add_argument("--force-reinit", action="store_true",
                    help="overwrite an existing empty-seed registry. Refused otherwise: "
                         "an --init over a run in progress would discard everything the "
                         "loop had induced so far and silently restart it from empty.")
    ap.add_argument("--requeue-provider-flags", action="store_true",
                    help="one-off: requeue problems FLAGGED by provider errors (review-stage "
                         "ones resume at review; annotate-stage ones restart). With --dry-run, "
                         "list only")
    ap.add_argument("--hybrid", action="store_true",
                    help="with --run: the reviewer waits P_seed on Vertex, then falls back to "
                         "OpenRouter within exam_eval.router's budget; stop at --deadline")
    ap.add_argument("--deadline", default=None,
                    help="with --hybrid: HH:MM (next, IST), +20m / +2h, or ISO. No new problem "
                         "starts after it")
    args = ap.parse_args()
    if args.hybrid and not args.deadline:
        ap.error("--hybrid needs --deadline")

    registry_path = registry_path_for(args.family, args.registry)
    db_path = Path(args.db)
    out_root = Path(args.out_root)

    _assert_isolated(registry_path, db_path, out_root, quiet=False)
    if args.check_isolation:
        return

    if args.requeue_provider_flags:
        requeue_provider_flags(store_mod.Store(db_path), _session_for(args.family, registry_path),
                               dry_run=args.dry_run)
        return

    if args.dry_run:
        problems = config.iter_training_problems()
        family_problems = [p for p in problems
                           if p.book in config.SESSIONS[args.family].books]
        paired_n = len(control_problem_order(args.family))
        n = args.limit or (len(family_problems) if args.unpaired else paired_n)
        if not args.unpaired:
            print(f"\n  paired with the control: {paired_n} DONE problems, control order")
        low, high = EMPTY_SEED_SURCHARGE
        base = n * MEASURED_TMUA_ANNOTATOR_COST_PER_PROBLEM
        review = n * MEASURED_TMUA_REVIEWER_COST_PER_PROBLEM
        print(f"\n  family {args.family}: {len(family_problems)} training problems available, "
              f"{n} in scope")
        print(f"  annotator {args.annotator}   reviewer {args.reviewer}")
        print(f"  annotator (OpenRouter)  {n} x ${MEASURED_TMUA_ANNOTATOR_COST_PER_PROBLEM:.3f}"
              f"/problem = ${base:.0f}  ->  ${base * low:.0f} - ${base * high:.0f} "
              f"with the {low}-{high}x empty-seed surcharge")
        print(f"  reviewer  (Vertex)      {n} x ${MEASURED_TMUA_REVIEWER_COST_PER_PROBLEM:.3f}"
              f"/problem = ${review:.0f}  ->  ${review * low:.0f} - ${review * high:.0f}  "
              f"(billed separately)")
        print("\n  --dry-run: nothing written, nothing called.")
        return

    if args.init:
        if registry_path.exists() and not args.force_reinit:
            existing = registry_io.load_registry(registry_path)
            raise SystemExit(
                f"{registry_path} already exists ({len(existing.get('types', {}))} types, "
                f"{len(existing.get('known_theorems', {}))} theorems, generation "
                f"{existing.get('registry_generation', 0)}).\n"
                "  Re-initialising would throw away whatever the loop has induced so far. "
                "Pass --force-reinit if that is what you mean.")
        seed_ids = [s.strip() for s in args.seed_types.split(",") if s.strip()]
        source = registry_io.load_registry(config.REGISTRY_PATH)
        registry = build_empty_seed(seed_ids, source)
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        registry_io.save_registry(registry, registry_path)
        print(f"\n  wrote empty seed: {registry_path}")
        print(f"    {len(registry['types'])} types ({', '.join(registry['types'])}), "
              f"0 theorems")

        out_root.mkdir(parents=True, exist_ok=True)
        store = store_mod.Store(db_path)
        session = _session_for(args.family, registry_path)
        orch = orchestrator.ProductionOrchestrator(
            store, config.MODELS[args.annotator], config.MODELS[args.reviewer],
            auto_mode=True, session=session)
        problems = [p for p in config.iter_training_problems() if p.book in session.books]
        if not args.unpaired:
            order = control_problem_order(args.family)
            by_id = {p.id: p for p in problems}
            missing = [pid for pid in order if pid not in by_id]
            if missing:
                raise SystemExit(f"{len(missing)} control problem(s) not in the training corpus: "
                                 f"{missing[:5]}")
            problems = [by_id[pid] for pid in order]
            print(f"    paired with the control: its {len(problems)} DONE problems, in the "
                  f"order it processed them")
        # One at a time with a tick between, so created_at -- which is what
        # next_pending_problem orders by -- cannot tie and reorder the queue.
        for p in problems:
            orch.enqueue([p])
            time.sleep(0.002)
        print(f"    enqueued {len(problems)} {args.family} problems into {db_path.name}")
        print("\n  next: --run")
        return

    if args.run:
        if not registry_path.exists():
            raise SystemExit(f"no empty-seed registry at {registry_path}; run --init first")
        # Redirect the annotation output for THIS PROCESS ONLY. _finalize_done
        # reads the module global at write time, so rebinding it here is what
        # keeps induced annotations out of type_annotations/.
        config.FINAL_ANNOTATIONS_DIR = out_root
        out_root.mkdir(parents=True, exist_ok=True)

        from exam_eval import router

        store = store_mod.Store(db_path)
        session = _session_for(args.family, registry_path)
        llm.OTHER_RETRY_DEADLINE_S = ANNOTATOR_RETRY_DEADLINE_S
        llm.ROUTER_CONSUMER_PREFIX = "seed"
        deadline_ts, pace, routing = None, None, None
        if args.hybrid:
            deadline_ts = router.parse_deadline(args.deadline)
            pace = SeedPace(store, session.books, deadline_ts)
            routing = orchestrator.ReviewerRouting(patience_s=pace.patience_s,
                                                   deadline_ts=deadline_ts)
        orch = orchestrator.ProductionOrchestrator(
            store, config.MODELS[args.annotator], config.MODELS[args.reviewer],
            auto_mode=True, session=session, reviewer_routing=routing,
            flag_provider_errors=False)

        def publish(state: str = "running") -> None:
            if pace is None:
                return
            try:
                router.record_snapshot("seed", pace.snapshot(state))
            except Exception as e:
                print(f"  [router] snapshot failed: {e}", flush=True)

        print(f"\n  running {args.family} from the empty seed, auto-gated "
              f"(max {config.AUTO_MAX_REVIEW_ROUNDS} review rounds/problem)")
        print(f"  annotator {args.annotator}  reviewer {args.reviewer}")
        if deadline_ts:
            print(f"  hybrid: reviewer falls back to OpenRouter after P_seed "
                  f"(now {pace.patience_s() / 60:.1f} min); no new problem after "
                  f"{router.clock(deadline_ts)} IST", flush=True)
        publish()
        done, started, unavailable = 0, time.time(), 0
        state = "done"
        while True:
            if args.limit and done >= args.limit:
                print(f"\n  --limit {args.limit} reached.")
                break
            if deadline_ts and time.time() >= deadline_ts:
                print(f"\n  deadline {router.clock(deadline_ts)} reached; stopping at a problem boundary.")
                state = "stopped"
                break
            try:
                problem_id = orch.process_next()
            except orchestrator.ProviderUnavailable as e:
                unavailable += 1
                print(f"  provider unavailable ({unavailable}/3), problem left resumable: "
                      f"{str(e)[:160]}", flush=True)
                router.record_event("seed", "provider-unavailable", str(e)[:200])
                if unavailable >= 3:
                    print("\n  3 provider failures in a row; stopping. Rerun --run to resume.")
                    state = "stopped"
                    break
                time.sleep(60)
                continue
            unavailable = 0
            if problem_id is None:
                print("\n  queue drained.")
                break
            done += 1
            if pace is not None:
                pace.done = done
            registry = registry_io.load_registry(registry_path)
            spend = store.cost_summary(session.books)["total_cost_usd"]
            print(f"  [{done:3d}] {problem_id:44s} registry "
                  f"{len(registry['types']):2d}T/{len(registry.get('known_theorems', {})):3d}Th"
                  f"  ${spend:.2f}  {time.time() - started:.0f}s", flush=True)
            publish()

        publish(state)
        counts = store.status_counts(session.books)
        print(f"\n  status: {dict(counts)}")
        print(f"  spend:  ${store.cost_summary(session.books)['total_cost_usd']:.2f}")
        print_route_mix(store, session.books)
        print_recovery(recovery_report(registry_io.load_registry(registry_path), args.family))
        return

    if args.report:
        if not registry_path.exists():
            raise SystemExit(f"no empty-seed registry at {registry_path}")
        report = recovery_report(registry_io.load_registry(registry_path), args.family)
        print_recovery(report)
        if db_path.exists():
            print_route_mix(store_mod.Store(db_path), _session_for(args.family, registry_path).books)
        out = ABLATION_ROOT / f"{args.family}_recovery.json"
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n  wrote {out}")
        return

    ap.error("pass one of --init, --run, --report, --dry-run, --check-isolation")


if __name__ == "__main__":
    main()
