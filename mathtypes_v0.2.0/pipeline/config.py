"""Central configuration: paths, model registry + prices, budgets, and the
corpus loader that turns annotations.jsonl records into orchestrator input.

All prices are USD per 1M tokens. LiteLLM does not know the price of preview
models (see eval/jee-adv-evals/jee_eval_runner.py:56-67, which had to
register a $0 cost for one unmapped model to avoid exceptions) so we keep our
own table and treat LiteLLM's `response_cost` as a cross-check, not the
source of truth.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent          # mathtypes_v0.2.0/
REPO_ROOT = BASE_DIR.parent                                  # full-ape/

# The JEE Advanced registry, and the default for anything that predates the
# per-exam split. Deliberately left at this path: eval/jee-adv-evals/
# generate_prompt.py:32 and hardset_mathtypes_runner.py:429 hardcode it, and
# the JEE registry is the right one for those runs anyway. Per-exam registries
# live in REGISTRIES_DIR; see SESSIONS below and pipeline/split_registries.py.
REGISTRY_PATH = BASE_DIR / "registry.json"
REGISTRIES_DIR = BASE_DIR / "registries"
# Entries pulled out of registry.json by pipeline/quarantine_eval_sourced.py
# because their source_problem is an eval-set problem. Stowed, not deleted.
REGISTRY_QUARANTINE_PATH = BASE_DIR / "registry_quarantine_eval_sourced.json"
# Entries a registry audit merged, demoted, generalised, repaired or removed.
# Every touched entry is written here VERBATIM before it is changed, including
# ones that survive in modified form, so any edit is recoverable without
# digging through git. Append-only; see pipeline/audit_registry_v2.py.
REGISTRY_STASH_PATH = BASE_DIR / "registry_stash.json"
# The held-out set the type system is scored against — registry provenance
# must never trace back into it (CLAUDE.md's train/eval separation).
EVAL_SET_CSV = REPO_ROOT / "datasets" / "jee_hard_questions_math.csv"
ANNOTATIONS_ROOT = BASE_DIR / "annotations"                   # image corpus (wiley_objective/, cengage_algebra/, ...)
ANNOTATIONS_TRAINING_ROOT = BASE_DIR / "annotations_training"  # past-paper corpus (<exam>/<paper>/questions.jsonl)
FINAL_ANNOTATIONS_DIR = BASE_DIR / "type_annotations"          # production output, mirrors v0.1.0 annotations/<source>/*.json
STAGING_DIR = BASE_DIR / "staging"
# Separate from normal type/theorem staging: proposals whose verify.method
# is NEEDS_NEW_METHOD require writing real dispatch code in verifier.py
# before they can ever be merged — an engineering commitment, not a data
# review. Accepting one in the GUI stages it here instead of touching
# registry.json; pipeline/promote_verify_method.py is the explicit,
# separate step that promotes it once the method actually exists.
NEEDS_NEW_METHOD_STAGING_DIR = STAGING_DIR / "needs_new_verify_method"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
DB_PATH = BASE_DIR / "pipeline_state.sqlite3"

PILOT_DIR = BASE_DIR / "pilot"
PILOT_RESULTS_DIR = PILOT_DIR / "results"
PILOT_ANNOTATIONS_DIR = PILOT_RESULTS_DIR / "annotations"
PILOT_REVIEWS_DIR = PILOT_RESULTS_DIR / "reviews"
PILOT_HUMAN_LABELS_DIR = PILOT_RESULTS_DIR / "human_labels"
PILOT_LEDGER_PATH = PILOT_RESULTS_DIR / "ledger.jsonl"
# Presence of this file means "a GUI-driven pilot run was active and was
# not cleanly finished or explicitly stopped" — written on /api/pilot/start,
# deleted only on natural completion or an explicit Stop. pipeline/server.py
# checks for it on process startup so a server restart (crash, or the
# deliberate restart needed to pick up a code change) resumes exactly where
# it left off instead of losing the run's configuration — the CELL results
# were always safe on disk regardless (that's the whole idempotent-grid
# design), but the config (which models, N, variant) previously lived only
# in memory and vanished on restart.
PILOT_ACTIVE_RUN_PATH = PILOT_RESULTS_DIR / "active_run.json"

# Books currently populated with images (see mathtypes_v0.2.0/annotations_tool/books.py
# for the full 6-book registry — only these two have data as of this writing).
BOOK_KEYS = ["wiley_objective", "cengage_algebra"]


@dataclass(frozen=True)
class SessionSpec:
    """One independently start/stoppable annotation session.

    A session owns a registry file and a slice of the problem queue. The slice
    is defined by `books` because iter_training_problems() already sets
    `book` to the exam family (config.py's `book=rec.get("exam", ...)`), so
    the existing problems.book column is the exam dimension — no new column,
    and FINAL_ANNOTATIONS_DIR/<book> output stays per-exam even where two
    exams pool a registry.
    """
    key: str
    display_name: str
    books: tuple[str, ...]
    registry_path: Path


# The five families. ITA and IME pool one registry (closely related Brazilian
# engineering entrance exams, near-identical syllabus) while still writing
# annotations to their own type_annotations/<exam>/ directories.
#
# Why separate registries at all: {{THEOREMS_BLOCK}} goes into both
# annotate_fused.md and review.md, so a shared registry means every family pays
# for every other family's theorem growth. Measured on the first 85 problems,
# cost per problem roughly doubled ($0.67 -> $1.33 across time-ordered
# quartiles) with prompt tokens per call up 88%, while the type count moved
# only +5 — it is theorem accumulation, and it is per-exam.
SESSIONS: dict[str, SessionSpec] = {
    "jee_advanced": SessionSpec(
        key="jee_advanced",
        display_name="JEE Advanced",
        books=("jee_advanced",),
        registry_path=REGISTRY_PATH,
    ),
    "oxford_tmua": SessionSpec(
        key="oxford_tmua",
        display_name="Oxford TMUA",
        books=("oxford_tmua",),
        registry_path=REGISTRIES_DIR / "oxford_tmua.json",
    ),
    "brazil_ita_ime": SessionSpec(
        key="brazil_ita_ime",
        display_name="Brazil ITA + IME",
        books=("brazil_ita", "brazil_ime"),
        registry_path=REGISTRIES_DIR / "brazil_ita_ime.json",
    ),
    "cmi": SessionSpec(
        key="cmi",
        display_name="CMI MSc/PhD",
        books=("cmi_entrance_msc_phd",),
        registry_path=REGISTRIES_DIR / "cmi.json",
    ),
    "csir_net": SessionSpec(
        key="csir_net",
        display_name="CSIR-NET",
        books=("csir_net",),
        registry_path=REGISTRIES_DIR / "csir_net.json",
    ),
}

SESSION_REGISTRY_PATHS = {k: s.registry_path for k, s in SESSIONS.items()}

# The session a book belongs to, for tagging and for the GUI's "which panel
# does this problem belong in" question. Books with no session (wiley_objective,
# cengage_algebra — the parked book runs) map to None.
BOOK_TO_SESSION = {book: s.key for s in SESSIONS.values() for book in s.books}

DEFAULT_SESSION_KEY = "jee_advanced"


def session_for(key: str | None) -> SessionSpec:
    """Resolve a session key, falling back to JEE Advanced. The fallback is
    what keeps the pre-split unscoped /api/run/* routes meaningful."""
    return SESSIONS.get(key or DEFAULT_SESSION_KEY, SESSIONS[DEFAULT_SESSION_KEY])

# The training-corpus papers this pilot runs on: six JEE Advanced papers
# (2012-2014, both papers per year) for the saturation curve, plus one TMUA
# paper as a transfer probe — does a JEE-built registry survive contact with
# a different exam family. 140 problems. Kept as an explicit list rather than
# derived from a cap so the run is reproducible after more papers land in
# annotations_training/.
PILOT_TRAINING_PAPERS = [
    "train_jee_adv_2012_p1", "train_jee_adv_2012_p2",
    "train_jee_adv_2013_p1", "train_jee_adv_2013_p2",
    "train_jee_adv_2014_p1", "train_jee_adv_2014_p2",
    "train_tmua_2017_p1",
]

# Deterministic ordering seed. Problem selection for any N must be a stable
# prefix of the shuffle for any larger N — never resample.
PILOT_SEED = 20260805

# Self-correction retry budget per problem before flagging for human review
# (CLAUDE.md: "verification feedback creates a self-correction loop";
# v0.1.0 had no loop at all, so there is no existing number to inherit — this
# is the number named in the plan's design decisions).
RETRY_BUDGET = 5

# Spend is never enforced as a hard stop — warn only (explicit decision).
SPEND_WARN_MULTIPLIER = 2.0

# Hard wall-clock cap per step verification. sympy's numeric-equivalence
# fallback (check_symbolic_equivalence -> _numerical_check on Integral(...)
# expressions) can run effectively forever on certain oscillatory/singular
# integrands — confirmed via faulthandler on
# mathtypes-v0.1.0/annotations/jee-adv-hard/..._q5_...page28.png.json step 2
# (apply_integral_reflection), which never returns. Since verification runs
# synchronously inside the strict-serial orchestrator, one such step would
# wedge the entire pipeline forever with no visibility. See
# verify_runner.py:_run_step.
VERIFY_STEP_TIMEOUT_S = 10

# Verification runs in a killable child process (pipeline/verify_worker.py),
# because the timeout above is only enforceable if something can actually
# stop the work. It could not when verification ran on a thread: an exec'd
# theorem body reaching sympy's heuristic GCD bottoms out in `math.gcd` on
# thousand-digit integers, a C call that holds the GIL and ignores every
# in-process interruption mechanism. On 2026-09-17 one of those pinned a core
# for 45+ minutes, starved the thread holding store._db_lock, and through the
# blocking DB read in the /api/events SSE generator took the whole console
# down. See verify_worker.py for the full chain.
#
# Startup gets its own, larger budget: a cold worker has to import sympy
# (~1s) before it can answer anything, which is already most of a per-step
# budget on its own.
VERIFY_WORKER_STARTUP_TIMEOUT_S = 60

# Backstop ceiling per worker process, deliberately generous. The wall-clock
# kill is the actual guarantee; this only stops a runaway from thrashing the
# machine into swap during the seconds before that kill lands.
#
# It is set this high on evidence. On Windows this becomes a Job Object
# ProcessMemoryLimit, which caps *committed* memory, not working set — and
# for a sympy worker commit runs far above RSS. A 1024 limit measured a
# steady-state working set of only ~139MB across 3100 real steps, yet still
# produced nondeterministic MemoryErrors that turned two genuine PASSes into
# ERRORs in a differential run. A verifier that fails open under memory
# pressure is worse than no ceiling at all, so the ceiling sits far above
# anything legitimate verification has been observed to need.
VERIFY_WORKER_MEMORY_LIMIT_MB = 4096

# `informal_step`'s verify.method is `none` — it can never fail the
# deterministic verifier, making it a zero-risk move for an annotator model.
# If >=50% of a problem's steps are informal_step AND it proposed zero new
# types/theorems, orchestrator.py's self-correction loop treats that as a
# correction case (not just FAIL/ERROR) rather than silently finalizing it.
# Confirmed necessary in practice: wiley_objective_ch05_0009 sailed through
# as DONE with 12/12 steps informal_step and 0 proposals, even though the
# reviewer later judged most of those steps as plainly expressible with
# existing types. 0.5 is a starting threshold, not a tuned one.
INFORMAL_RATIO_GATE = 0.5

MAX_TOKENS_BY_STAGE = {
    "annotate": 56000,
    "correct": 56000,
    "justify": 4000,
    "regenerate": 56000,
    "review": 32000,
}
DEFAULT_MAX_TOKENS = 8000


# Models whose litellm_id starts with VERTEX_PREFIX bypass litellm and go
# through google-genai against Vertex AI (llm._vertex_completion). This is the
# configuration confirmed working by hand: vertexai=True, project "fullape",
# location "global" (Gemini 3.x preview ids are not served from regional
# endpoints). GOOGLE_APPLICATION_CREDENTIALS, if already set, wins over the
# default service-account path, so a collaborator can point at their own file
# without editing this.
VERTEX_PREFIX = "vertex/"
VERTEX_PROJECT = os.environ.get("VERTEX_PROJECT", "fullape")
VERTEX_LOCATION = os.environ.get("VERTEX_LOCATION", "global")
VERTEX_CREDENTIALS_PATH = os.environ.get(
    "GOOGLE_APPLICATION_CREDENTIALS",
    r"C:\Users\CoolA\Downloads\fullape-4343bfb40122.json")


@dataclass(frozen=True)
class ModelSpec:
    slug: str                 # short id used in file paths / config, e.g. "gemini-3-1-pro"
    litellm_id: str           # what's passed to litellm.completion(model=...)
    display_name: str
    input_price_per_1m: float
    output_price_per_1m: float
    vision: bool = True

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens / 1_000_000 * self.input_price_per_1m
            + completion_tokens / 1_000_000 * self.output_price_per_1m
        )


# The four pilot candidates from the brief, plus four more annotator-only
# candidates added after the N=30 pilot. Additional models can be added here
# (or layered in via MODELS.update(...) from a local override file) — the
# pilot grid keys everything off `slug`, so a new model just adds a new
# column that the idempotent runner fills in on the next invocation.
MODELS: dict[str, ModelSpec] = {
    # Routed via Vertex AI (project VERTEX_PROJECT, location "global"), NOT
    # OpenRouter and not litellm: the "vertex/" prefix sends it down
    # llm._vertex_completion, which calls google-genai directly with the
    # service-account file below. Moved off OpenRouter on 2026-09-22 so the
    # reviewer bills to the Vertex project rather than the OpenRouter balance
    # -- which also means its spend is accounted separately from every
    # OpenRouter-billed stage (see cost_estimate_ablations.py).
    # "gemini-3.1-pro" (no -preview) 404s on Vertex/global; the -preview id
    # was confirmed to answer. The slug never moves, so nothing keyed off it
    # (llm_calls.model_slug, PRODUCTION_REVIEWER_SLUG,
    # proposals.llm_reviewer_slug, the pilot grid columns) is affected.
    # $2/$12 is Vertex's <=200k-context rate, the same as OpenRouter's.
    "gemini-3-1-pro": ModelSpec(
        slug="gemini-3-1-pro",
        litellm_id="vertex/gemini-3.1-pro-preview",
        display_name="Gemini 3.1 Pro",
        input_price_per_1m=2.0,
        output_price_per_1m=12.0,
    ),
    "gemini-3-6-flash": ModelSpec(
        slug="gemini-3-6-flash",
        litellm_id="openrouter/google/gemini-3.6-flash",
        display_name="Gemini 3.6 Flash",
        input_price_per_1m=1.50,
        output_price_per_1m=7.50,
    ),
    "gpt-5-6-sol": ModelSpec(
        slug="gpt-5-6-sol",
        litellm_id="openrouter/openai/gpt-5.6-sol",
        display_name="GPT-5.6 Sol",
        input_price_per_1m=5.0,
        output_price_per_1m=30.0,
    ),
    "claude-opus-5": ModelSpec(
        slug="claude-opus-5",
        litellm_id="openrouter/anthropic/claude-opus-5",
        display_name="Claude Opus 5",
        input_price_per_1m=5.0,
        output_price_per_1m=25.0,
    ),
    "kimi-k3": ModelSpec(
        slug="kimi-k3",
        litellm_id="openrouter/moonshotai/kimi-k3",
        display_name="Kimi K3",
        input_price_per_1m=2.80,
        output_price_per_1m=14.0,
    ),
    "muse-spark-1-2": ModelSpec(
        slug="muse-spark-1-2",
        litellm_id="openrouter/meta/muse-spark-1.2",
        display_name="Muse Spark 1.2",
        input_price_per_1m=1.25,
        output_price_per_1m=4.25,
    ),
    # ── adversary-only entries ───────────────────────────────────────────
    # These two are SOLVER models from exam_eval/config.py, registered here so
    # pipeline/verifier_soundness.py's --model can reach them. They are not
    # annotator or reviewer candidates and must not be used as either: nothing
    # that authored or approved a registry entry should also be scored on it.
    #
    # Why they are the right adversaries for the soundness arm:
    #   - independence. Neither has annotated, reviewed, or authored a theorem
    #     body. Different families from qwen3-8-max (annotator) and
    #     gemini-3-1-pro (reviewer). The one contact point is that
    #     muse-spark-1-2 was a pilot annotator and three theorems carry
    #     `pilot_convergence` provenance -- but the pilot contributed only the
    #     NAMES, add_pilot_theorems.py hand-wrote the bodies, and the bodies
    #     are what an attack targets.
    #   - relevance. These are the models the verifier scores in the main
    #     results, so "can the model we evaluate fool the checker we evaluate
    #     it with" is the realistic threat model rather than a worst case.
    #   - price. At these rates the FULL population of PASS steps costs about
    #     $0.50-0.62 per model, against $10.80 for gemini-3-6-flash, so there
    #     is no reason to sample at all.
    #
    # Prices are this account's billed rates, matching
    # jee_eval_runner._CUSTOM_MODEL_COSTS. For glm that is deliberately HALF
    # litellm's table figure ($0.15/$0.50), which is wrong for us -- so
    # LLMCallResult.cost_usd (computed from these fields) is the trustworthy
    # number and litellm_cost_usd will read 2x high for glm.
    "glm-5.3-flash": ModelSpec(
        slug="glm-5.3-flash",
        litellm_id="openrouter/z-ai/glm-5.3-flash",
        display_name="GLM 5.3 Flash",
        input_price_per_1m=0.075,
        output_price_per_1m=0.25,
    ),
    "muse-spark-1.3-contributor": ModelSpec(
        slug="muse-spark-1.3-contributor",
        litellm_id="openrouter/meta/muse-spark-1.3-contributor",
        display_name="Muse Spark 1.3 Contributor",
        input_price_per_1m=0.10,
        output_price_per_1m=0.20,
    ),
    "qwen3-8-max": ModelSpec(
        slug="qwen3-8-max",
        litellm_id="openrouter/qwen/qwen3.8-max",
        display_name="Qwen3.8 Max",
        input_price_per_1m=2.0,
        output_price_per_1m=6.0,
    ),
}

# Alternate serving routes a caller can ask for per call (llm.call_llm's
# route_override), e.g. the seed reviewer's OpenRouter fallback when Vertex's
# shared pool is full. Same model and same slug, so llm_calls.model_slug and
# everything keyed on it still see one reviewer; llm_calls.litellm_id records
# which route answered. OpenRouter bills Gemini 3.1 Pro at the same $2/$12.
EXPLICIT_ROUTES = {
    "gemini-3-1-pro": {"openrouter": "openrouter/google/gemini-3.1-pro-preview"},
}


def route_spec(model: ModelSpec, route: str) -> ModelSpec:
    from dataclasses import replace
    try:
        return replace(model, litellm_id=EXPLICIT_ROUTES[model.slug][route])
    except KeyError:
        raise ValueError(f"no {route!r} route registered for {model.slug}") from None


# Reviewers: pared down from all four original models to just two — the
# N=30 pilot found running every model as a reviewer redundant, so only
# Gemini 3.1 Pro and Claude Opus 5 review. 
DEFAULT_REVIEWER_SLUGS = ["gemini-3-1-pro", "claude-opus-5"]

# Annotators: every registered model. muse-spark-1-2 was blocked for a
# while (every pilot cell 403'd with "18+ age confirmation" required on the
# OpenRouter account) and was temporarily dropped from this default; its 30
# flagged/null cells were deleted from pilot/results/annotations/ at that
# time rather than left as stubs, since a flagged cell still
# fingerprint-matches as "done" and the idempotent grid would never retry
# it. Re-included now that it's unblocked — the grid picks up its 30 cells
# as missing and runs them fresh.
# Adversary-only entries are excluded: the pilot grid would otherwise gain two
# columns of models that were never pilot candidates, and a solver model must
# never annotate a registry it is later scored against.
ADVERSARY_ONLY_SLUGS = ["glm-5.3-flash", "muse-spark-1.3-contributor"]

DEFAULT_ANNOTATOR_SLUGS = [s for s in MODELS if s not in ADVERSARY_ONLY_SLUGS]

# The production console's starting pair, locked after the N=30 pilot:
# qwen3-8-max annotates (3.0 proposals/problem at 0.969 type coverage — the
# proposal richness registry-building wants, at a third of Opus's price),
# gemini-3-1-pro reviews. Named explicitly because the GUI previously
# defaulted to DEFAULT_ANNOTATOR_SLUGS[0]/DEFAULT_REVIEWER_SLUGS[0], i.e.
# whichever model happened to be first in MODELS — silently gemini-3-1-pro
# as its own annotator, which is both the wrong model and a self-review.
# Still live-adjustable from the GUI (/api/run/configure).
PRODUCTION_ANNOTATOR_SLUG = "qwen3-8-max"
PRODUCTION_REVIEWER_SLUG = "gemini-3-1-pro"

# Auto mode (annotator + reviewer, no human gate) promotes the reviewer's
# advisory verdict into the actual accept/reject decision. A REJECT feeds
# the reviewer's rationale back as a correction round, which lands at
# AWAITING_HUMAN again and would be re-reviewed — an unbounded
# review/correct/review cycle spending real budget with nobody watching.
# This caps those cycles per problem; on exhaustion the problem is FLAGGED
# for a human instead of being auto-committed or looped on further.
AUTO_MAX_REVIEW_ROUNDS = 2

# Estimated calls/tokens per problem, used only for the --dry-run cost
# projection. Fit from `ledger.jsonl` once real data exists — see
# pilot/analyze.py:refit_estimates(). Proposal rate and correction rate have
# no v0.1.0 precedent (it never ran the verifier or a correction loop), so
# treat this table as a prior, not a measurement.
COST_ESTIMATE = {
    "annotate": {"in": 12_500, "out": 4_500, "calls_per_problem": 1.0},
    "correct": {"in": 15_000, "out": 2_500, "calls_per_problem": 0.9},
    "justify": {"in": 16_000, "out": 900, "calls_per_problem": 0.40},
    "regenerate": {"in": 17_000, "out": 3_000, "calls_per_problem": 0.12},
    "review": {"in": 13_500, "out": 1_800, "calls_per_problem": 1.0},  # per review, not per problem
}


def load_json(path: Path | str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json_atomic(path: Path | str, data: Any) -> None:
    """Write via temp file + os.replace so a crash mid-write never leaves a
    truncated registry.json (registry_io.py relies on this for merges)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


@dataclass(frozen=True)
class Problem:
    """One row from a book's annotations.jsonl or a training paper's
    questions.jsonl, resolved to an absolute image path."""
    id: str
    book: str
    chapter: str
    topic: str
    problem_label: str
    question_type: str
    has_figure: bool
    correct_answer_hint: str  # v0.2.0 records don't carry a parsed answer; empty unless notes say otherwise
    image_path: Path
    raw_record: dict = field(default_factory=dict)
    # Training-corpus records crop the official worked solution to its own
    # image; book records bake question and solution into one crop (which is
    # why _SOLUTIONLESS_LABEL_PREFIXES exists at all). Carrying it separately
    # keeps the annotator's task identical across both corpora — see
    # orchestrator.build_annotate_messages.
    solution_image_path: Path | None = None


# Prefixes of `problem_label` that mark answer-only exercises — question +
# final answer, no worked solution at all (confirmed by inspecting the
# source images directly: wiley_objective_ch01_0002.png / "Your Turn 1.1"
# and cengage_algebra_ch01_0016.png / "Concept Application Exercise 1.1.1"
# both show a question and a bare "Ans." line, nothing else). There is
# nothing to decompose into solution_steps for these — the annotator model
# would either fabricate a solution or produce a single informal_step,
# neither of which is real data. Matched case-insensitively as a prefix so
# "Your Turn 4.2b" etc. still match. 290 Wiley + 125 Cengage records as of
# this writing; general enough to apply to books not yet populated too.
_SOLUTIONLESS_LABEL_PREFIXES = ("your turn", "concept application exercise")


def _is_solutionless(record: dict) -> bool:
    label = record.get("problem_label", "").strip().lower()
    return label.startswith(_SOLUTIONLESS_LABEL_PREFIXES)


def iter_all_problems(include_solutionless: bool = False) -> list[Problem]:
    """Load every problem across all populated books, skip records whose
    image is missing on disk (guards against the 2 known orphan-PNG /
    missing-record mismatches in cengage_algebra), and — by default — skip
    answer-only exercises with no worked solution to annotate (see
    _is_solutionless). `include_solutionless=True` is an escape hatch for
    tooling that wants the full corpus (e.g. auditing exclusions), not for
    the annotation pipeline itself."""
    problems: list[Problem] = []
    for book in BOOK_KEYS:
        jsonl_path = ANNOTATIONS_ROOT / book / "annotations.jsonl"
        if not jsonl_path.exists():
            continue
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not include_solutionless and _is_solutionless(rec):
                    continue
                image_path = BASE_DIR / rec["image_path"]
                if not image_path.exists():
                    continue
                problems.append(Problem(
                    id=rec["id"],
                    book=rec.get("book", book),
                    chapter=rec.get("chapter", ""),
                    topic=rec.get("topic", ""),
                    problem_label=rec.get("problem_label", ""),
                    question_type=rec.get("question_type", "Subjective"),
                    has_figure=rec.get("has_figure", False),
                    correct_answer_hint="",
                    image_path=image_path,
                    raw_record=rec,
                ))
    return problems


def _training_paper_dirs() -> dict[str, Path]:
    """paper key -> annotations_training/<exam>/<paper>/ for every paper that
    has a questions.jsonl. Paper keys are unique across exams (they carry
    their own exam prefix: train_jee_adv_*, train_tmua_*, ...), so callers
    name a paper without naming its exam."""
    out = {}
    if not ANNOTATIONS_TRAINING_ROOT.exists():
        return out
    for exam_dir in sorted(p for p in ANNOTATIONS_TRAINING_ROOT.iterdir() if p.is_dir()):
        for paper_dir in sorted(p for p in exam_dir.iterdir() if p.is_dir()):
            if (paper_dir / "questions.jsonl").exists():
                out[paper_dir.name] = paper_dir
    return out


def iter_training_problems(paper_keys: list[str] | None = None) -> list[Problem]:
    """Load problems from the past-paper training corpus. Kept separate from
    iter_all_problems() on purpose: mixing the two would change the problem
    universe the book pilot's deterministic ordering was computed over, which
    would break the "N=50 selection is a superset of N=30's" guarantee for
    every result already on disk.

    `book` carries the exam and `chapter` the paper, so the existing
    --book filter, the store schema, and the FINAL_ANNOTATIONS_DIR/<book>
    output layout all keep working unchanged. Proof questions are skipped:
    there is no final answer to verify and no step decomposition the
    deterministic verifier can score, which is the same reason
    _is_solutionless() drops answer-only book exercises."""
    dirs = _training_paper_dirs()
    keys = paper_keys if paper_keys is not None else sorted(dirs)
    unknown = [k for k in keys if k not in dirs]
    if unknown:
        raise ValueError(f"unknown training paper(s) {unknown}; known: {sorted(dirs)}")

    problems: list[Problem] = []
    for key in keys:
        paper_dir = dirs[key]
        with open(paper_dir / "questions.jsonl", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("is_proof"):
                    continue
                image_path = BASE_DIR / rec["image_path"]
                if not image_path.exists():
                    continue
                solution_image = None
                if rec.get("solution_image_filename"):
                    candidate = paper_dir / "images" / rec["solution_image_filename"]
                    if candidate.exists():
                        solution_image = candidate
                problems.append(Problem(
                    id=rec["id"],
                    book=rec.get("exam", paper_dir.parent.name),
                    chapter=rec.get("paper", key),
                    topic=rec.get("topic", ""),
                    problem_label=f"{rec.get('paper_label', '')} Q{rec.get('question_number', '')}".strip(),
                    question_type=rec.get("question_type", "Subjective"),
                    has_figure=rec.get("has_figure", False),
                    correct_answer_hint=str(rec.get("correct_answer") or ""),
                    image_path=image_path,
                    raw_record=rec,
                    solution_image_path=solution_image,
                ))
    return problems


def deterministic_pilot_order(problems: list[Problem], seed: int = PILOT_SEED) -> list[Problem]:
    """Stable shuffle: N=50's selection is guaranteed to be a superset of
    N=30's, because both are prefixes of the same permutation. Sort by id
    first so the permutation itself is reproducible regardless of on-disk
    iteration order (jsonl append order, filesystem order, etc.)."""
    import random
    ordered = sorted(problems, key=lambda p: p.id)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    return ordered


def fingerprint_for(litellm_id: str, kind: str) -> str:
    """Hash of (registry contents, every prompt template, model id, kind).
    Used by the pilot grid to detect a cell gone stale (edited prompt,
    changed registry) without re-running it — staleness is reported, never
    auto-fixed; `--refresh` opts in explicitly."""
    import hashlib
    h = hashlib.sha256()
    h.update(REGISTRY_PATH.read_bytes())
    for p in sorted(PROMPTS_DIR.glob("*.md")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    h.update(litellm_id.encode())
    h.update(kind.encode())
    return h.hexdigest()[:16]


def get_api_key_env_for(litellm_id: str) -> str:
    if litellm_id.startswith(VERTEX_PREFIX):
        return "GOOGLE_APPLICATION_CREDENTIALS"
    if litellm_id.startswith("openrouter/"):
        return "OPENROUTER_API_KEY"
    if litellm_id.startswith("anthropic/"):
        return "ANTHROPIC_API_KEY"
    if litellm_id.startswith("openai/"):
        return "OPENAI_API_KEY"
    if litellm_id.startswith("gemini/"):
        return "GOOGLE_API_KEY"
    return ""
