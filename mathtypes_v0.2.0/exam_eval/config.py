"""Central configuration for the multi-exam eval runner: which exams are
in scope, the model registry, paths, and the prompt-fingerprint used to
detect stale result cells.

This generalizes csir_net_eval/ (kept in place, not deleted) the same way
exam_annotator/ generalized csir_net_annotator/: CSIR-NET's data already
moved to the unified annotations/<exam>/<paper_key>/ layout in that earlier
migration, so its eval now runs through this one runner instead of a
CSIR-only copy. csir_net_eval/results/run-v1/ remains as a standalone
historical baseline for reference; this package starts its own fresh
results tree.

Like csir_net_eval, this is a plain "ask the model for a final answer,
score against the official answer key" benchmark -- no MathTypes type
system exists yet for these syllabi, so there is no compile/verify loop
here (contrast pipeline/ and eval/jee-adv-evals/, which do have one).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent.parent  # mathtypes_v0.2.0/
ANNOTATIONS_ROOT = BASE_DIR / "annotations"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Bump this to invalidate every cached result cell (forces --refresh-eligible
# staleness) after an intentional prompt/scoring-semantics change. The
# fingerprint also hashes prompts.py's and scoring.py's source, so most
# prompt/scoring edits are caught automatically -- this is for changes that
# don't touch either file.
PROMPT_VERSION = "1.0.0"

# The active run generation for THIS package's results tree (separate
# namespace from csir_net_eval's own run-v1/run-v2 -- different directory,
# no collision). Bump by hand, next to PROMPT_VERSION, whenever starting a
# new statistically-independent batch: a prompt variant, a scoring change,
# a temperature sweep, later a MathTypes-vs-baseline comparison.
CURRENT_RUN_TAG = "run-v1"

DEFAULT_TEMPERATURE = 0.0


@dataclass(frozen=True)
class ModelSpec:
    slug: str                        # short id used in file paths / CLI args
    litellm_id: str                  # passed to litellm.completion(model=...)
    display_name: str
    provider: str                    # "gemini" | "groq" | "nvidia_nim" -> selects the API-key pool (see keys.py)
    max_tokens: Optional[int] = None  # None = no cap passed to litellm at all (provider's own ceiling applies)


# litellm ids as confirmed by the user (post-cutoff model releases -- not
# independently verifiable against litellm's own registry here). Every
# model here is uncapped (max_tokens=None) EXCEPT qwen-3-6-27b, where Groq
# mandates an explicit cap -- a global token cap on the others was
# truncating responses before a "Final Answer:" line ever appeared (see
# csir_net_eval/config.py's history); don't reintroduce one when adding a
# new model here unless its provider requires it like Groq does.
MODELS: dict[str, ModelSpec] = {
    "gemma-4-31b": ModelSpec(
        # Swapped off Gemini-direct onto OpenRouter: litellm prices this id at
        # exactly $0.09/M in, $0.34/M out (confirmed against litellm's own
        # table), and it was worth it over the free Gemini tier's rate limits,
        # which were the dominant source of gemma-4-31b's Timeout/
        # ServiceUnavailable errors across every tag it has run on so far.
        # NOTE: every prior result under the "gemma-4-31b" slug (hardset-v1,
        # bl-hardset-v1, mt-audited-jee-22T75Th, ...) was produced by
        # Gemini's own hosting, not this endpoint. Google's Gemma weights
        # served through OpenRouter are not guaranteed byte-identical in
        # behavior to Gemini-direct -- a --fix or a fresh run now mixes two
        # serving paths under one slug/tag. Fine for finishing a run tag, but
        # worth a clean run_tag if you need a provider-uniform comparison.
        slug="gemma-4-31b", litellm_id="openrouter/google/gemma-4-31b-it",
        display_name="Gemma 4 31B", provider="openrouter", max_tokens=None,
    ),
    "gemma-4-26b-a4b": ModelSpec(
        slug="gemma-4-26b-a4b", litellm_id="gemini/gemma-4-26b-a4b-it",
        display_name="Gemma 4 26B A4B", provider="gemini", max_tokens=None,
    ),
    "qwen-3-6-27b": ModelSpec(
        slug="qwen-3-6-27b", litellm_id="groq/qwen/qwen3.6-27b",
        display_name="Qwen 3.6 27B", provider="groq", max_tokens=16384,
    ),
    "qwen-3-8-27b": ModelSpec(
        slug="qwen-3-8-27b", litellm_id="groq/qwen/qwen3.8-27b",
        display_name="Qwen 3.8 27B", provider="groq", max_tokens=16384,
    ),
    "nemotron-3-nano-omni-30b-a3b-reasoning": ModelSpec(
        slug="nemotron-3-nano-omni-30b-a3b-reasoning",
        litellm_id="nvidia_nim/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        display_name="Nemotron 3 Nano Omni 30B A3B (Reasoning)", provider="nvidia_nim", max_tokens=None,
    ),
    # Routed via OpenRouter rather than z.ai direct, so the provider pool is
    # "openrouter" and the key is an OpenRouter key (OPENROUTER_API_KEY_1).
    # Uncapped like the other non-Groq entries; OpenRouter passes the
    # upstream ceiling through.
    "glm-5.3-flash": ModelSpec(
        slug="glm-5.3-flash", litellm_id="openrouter/z-ai/glm-5.3-flash",
        display_name="GLM 5.3 Flash", provider="openrouter", max_tokens=None,
    ),
    # Also OpenRouter-routed, so all three share the one key pool. Note the
    # ids carry the upstream vendor prefix as OpenRouter spells it
    # (deepseek/..., meta/...) UNDER the openrouter/ routing prefix -- dropping
    # the openrouter/ part gives an id litellm cannot route: "deepseek/..." is
    # a different (native) provider, and bare "meta/..." resolves to no
    # provider at all despite appearing in litellm's price table.
    "deepseek-v4.1-flash": ModelSpec(
        slug="deepseek-v4.1-flash", litellm_id="openrouter/deepseek/deepseek-v4.1-flash",
        display_name="DeepSeek V4.1 Flash", provider="openrouter", max_tokens=None,
    ),
    "muse-spark-1.3-contributor": ModelSpec(
        slug="muse-spark-1.3-contributor",
        litellm_id="openrouter/meta/muse-spark-1.3-contributor",
        display_name="Muse Spark 1.3 Contributor", provider="openrouter", max_tokens=None,
    ),
    # Added for the registry-size ablation as a possible substitute for
    # glm-5.3-flash, which is 92% of that experiment's wall clock. Priced by
    # the user at $0.75/M in, $3.75/M out (see jee_eval_runner's override).
    #
    # UNVERIFIED: the litellm id follows the pattern of the other Google
    # models routed here (pipeline/config.py uses openrouter/google/
    # gemini-3.6-flash), but it has not been called from this repo. Smoke-test
    # with --limit 1 before committing to an arm.
    "gemini-3-8-flash": ModelSpec(
        slug="gemini-3-8-flash", litellm_id="openrouter/google/gemini-3.8-flash",
        display_name="Gemini 3.8 Flash", provider="openrouter", max_tokens=None,
    ),
    # Free, and an OpenRouter "stealth" listing: an unnamed model the upstream
    # provider is trialling anonymously. Two consequences worth knowing before
    # putting eval numbers next to the others'. First, what it actually IS can
    # change without the id changing, so a result from this slug is not
    # reproducible the way the named models' are -- always record the run date.
    # Second, stealth listings normally carry prompt-logging as the price of
    # being free; our prompts are published exam papers plus the registry, so
    # nothing confidential, but it is not a private call.
    "union-alpha": ModelSpec(
        slug="union-alpha", litellm_id="openrouter/stealth/union-alpha",
        display_name="Union Alpha (stealth, free)", provider="openrouter", max_tokens=None,
    ),
    # Direct Vertex AI, NOT OpenRouter -- distinct from "gemini-3-8-flash"
    # above (that slug is the OpenRouter-routed, still-unverified entry; this
    # one is the dot-spelled slug the user asked to wire up against Vertex
    # directly). litellm's "vertex_ai/<model>" route dispatches any id
    # containing "gemini" through its Gemini handler regardless of whether
    # the model is in litellm's own price table, so an unlisted/future id
    # like this one still works -- see llm.py's cost-lookup try/except.
    #
    # Vertex authenticates via a service-account JSON file
    # (GOOGLE_APPLICATION_CREDENTIALS, the standard Google SDK env var), not
    # a bearer API key, so this is the one MODELS entry whose provider has no
    # real per-worker "key" -- see PROVIDER_KEY_ENV_PREFIX's vertex_gemini
    # entry and keys.discover_keys' vertex_gemini special-case.
    "gemini-3.8-flash": ModelSpec(
        slug="gemini-3.8-flash", litellm_id="vertex_ai/gemini-3.8-flash",
        display_name="Gemini 3.8 Flash (Vertex)", provider="vertex_gemini", max_tokens=None,
    ),
    # NOT a solver. The process reward model for baselines/prm_probe.py, and the
    # model whose own answers that probe's anchoring test compares against
    # (run_hardset --run-tag prm-self-solve). Same Vertex route as the
    # reviewer in pipeline/config.py; the -preview id is the one that answers
    # on Vertex/global -- "gemini-3.1-pro" without it 404s.
    "gemini-3.1-pro": ModelSpec(
        slug="gemini-3.1-pro", litellm_id="vertex_ai/gemini-3.1-pro-preview",
        display_name="Gemini 3.1 Pro (Vertex, PRM)", provider="vertex_gemini", max_tokens=None,
    ),
}
# Reachable by name, never swept by default: a bare `run_hardset` must not
# start paying frontier prices for a model that is not in the solver table.
REFERENCE_ONLY_SLUGS = {"gemini-3.1-pro"}
DEFAULT_MODEL_SLUGS = [s for s in MODELS if s not in REFERENCE_ONLY_SLUGS]

# Numbered env vars per provider: GEMINI_API_KEY_1, GEMINI_API_KEY_2, ...,
# GROQ_API_KEY_1, ..., and NVIDIA_NIM_API_KEY_1, ... (see keys.py for
# discovery). vertex_gemini's "keys" are placeholder concurrency tokens, not
# real credentials -- see keys.discover_keys and llm.py.
PROVIDER_KEY_ENV_PREFIX = {
    "gemini": "GEMINI_API_KEY",
    "nvidia_nim": "NVIDIA_NIM_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "vertex_gemini": "VERTEX_GEMINI_API_KEY",
}

# ── One model, two serving routes ─────────────────────────────────────────
# Qwen 3.6 27B and Qwen 3.8 27B are the same weights on Groq and on
# OpenRouter. They are ONE model each: same slug, same result directories,
# same max_tokens cap, same fingerprint -- only the route a call takes
# differs, and it is picked once, here, from the keys in the environment:
#
#   QWEN_ROUTE=groq|openrouter   explicit, wins
#   otherwise                    OpenRouter if an OpenRouter key is set, else
#                                Groq if a Groq key is set, else as registered
#
# The route actually used is recorded on every result cell (`model` /
# `litellm_id`), so which cells came from which provider stays auditable.
ROUTE_ALIASES = {
    "qwen-3-6-27b": {"groq": "groq/qwen/qwen3.6-27b",
                     "openrouter": "openrouter/qwen/qwen3.6-27b"},
    "qwen-3-8-27b": {"groq": "groq/qwen/qwen3.8-27b",
                     "openrouter": "openrouter/qwen/qwen3.8-27b"},
}


def _has_key(provider: str) -> bool:
    prefix = PROVIDER_KEY_ENV_PREFIX[provider]
    return bool(os.environ.get(f"{prefix}_1") or os.environ.get(prefix))


def aliased_route() -> "str | None":
    forced = (os.environ.get("QWEN_ROUTE") or "").strip().lower()
    if forced:
        if forced not in ("groq", "openrouter"):
            raise SystemExit(f"QWEN_ROUTE={forced!r}: expected 'groq' or 'openrouter'")
        return forced
    if _has_key("openrouter"):
        return "openrouter"
    if _has_key("groq"):
        return "groq"
    return None


# Alternate routes taken only when a run asks for one with --api, never picked
# from the environment the way ROUTE_ALIASES are: a Vertex-registered model
# must not move to OpenRouter just because some OpenRouter key is set. Same
# contract otherwise -- same slug, same result directories, and the same
# fingerprint, because canonical_litellm_id maps the route back to the
# registered id. The route used is still recorded on every cell.
EXPLICIT_ROUTES = {
    "gemini-3.1-pro": {"openrouter": "openrouter/google/gemini-3.1-pro-preview"},
    # The hybrid baselines sweep's fallback (baselines.runner --hybrid). This
    # is the id the "gemini-3-8-flash" slug above registers, still UNVERIFIED
    # from this repo: smoke-test it (`--api openrouter --limit 1`) first.
    "gemini-3.8-flash": {"openrouter": "openrouter/google/gemini-3.8-flash"},
}


def canonical_litellm_id(litellm_id: str) -> str:
    """Every route of an aliased model maps to its registered id (Groq for
    ROUTE_ALIASES), so fingerprints and anything else keyed on identity see
    one model."""
    for routes in ROUTE_ALIASES.values():
        if litellm_id in routes.values():
            return routes["groq"]
    for slug, routes in EXPLICIT_ROUTES.items():
        if litellm_id in routes.values():
            return MODELS[slug].litellm_id
    return litellm_id


_ROUTE = aliased_route()
if _ROUTE:
    for _slug, _routes in ROUTE_ALIASES.items():
        MODELS[_slug] = replace(MODELS[_slug], litellm_id=_routes[_ROUTE], provider=_ROUTE)

# Vertex AI project/location for the vertex_gemini provider, matching the
# user-confirmed working config (vertexai=True, project="fullape",
# location="global"). Override per-invocation with the same-named env vars
# if the service account ever moves to a different project, or a specific
# region is needed instead of the "global" endpoint.
VERTEX_PROJECT = os.environ.get("VERTEX_PROJECT", "fullape")
VERTEX_LOCATION = os.environ.get("VERTEX_LOCATION", "global")

# vertex_gemini has no per-worker API key to discover (see above), so
# keys.discover_keys manufactures this many placeholder concurrency tokens
# when GOOGLE_APPLICATION_CREDENTIALS is set but no VERTEX_GEMINI_API_KEY_1..
# were given explicitly. Set those explicitly to raise/lower it instead of
# editing this default.
VERTEX_DEFAULT_CONCURRENCY = int(os.environ.get("VERTEX_DEFAULT_CONCURRENCY", "8"))

# The two serving paths a Gemma/Gemini-family MODELS entry can be routed
# through -- keys double as the litellm_id prefix and the provider (and thus
# key-pool) name, since both happen to coincide here. --api reroutes only
# entries whose litellm_id already starts with one of these prefixes (i.e.
# the google/Gemini family); every other provider is untouched.
API_ROUTE_PREFIXES = {
    "openrouter": "openrouter/google/",
    "gemini": "gemini/",
}


def resolve_model_specs(slugs: "list[str]", api: "str | None" = None) -> "dict[str, ModelSpec]":
    """MODELS entries for `slugs`, with Gemma/Gemini ones optionally rerouted
    via `api` ("openrouter" or "gemini").

    Only rewrites entries whose litellm_id already starts with one of
    API_ROUTE_PREFIXES (the google/Gemini family, e.g. gemma-4-31b,
    gemma-4-26b-a4b) -- everything else (Groq, NVIDIA NIM, non-Gemma
    OpenRouter models, ...) is returned as registered in MODELS, except for an
    EXPLICIT_ROUTES entry, which takes its listed route for `api`. Lets a run
    pick Gemini-direct (fewer rate-limit errors historically, see the
    gemma-4-31b comment above) vs OpenRouter (usually cheaper/steadier) per
    invocation instead of hand-editing this file.
    """
    specs = {}
    for slug in slugs:
        spec = MODELS[slug]
        if api is not None and api in EXPLICIT_ROUTES.get(slug, {}):
            spec = replace(spec, litellm_id=EXPLICIT_ROUTES[slug][api], provider=api)
        elif api is not None:
            for prefix in API_ROUTE_PREFIXES.values():
                if spec.litellm_id.startswith(prefix):
                    name = spec.litellm_id[len(prefix):]
                    new_prefix = API_ROUTE_PREFIXES[api]
                    spec = replace(spec, litellm_id=f"{new_prefix}{name}", provider=api)
                    break
        specs[slug] = spec
    return specs


@dataclass(frozen=True)
class ExamSpec:
    key: str            # matches PaperInfo.exam in exam_annotator/papers.py
    display_name: str
    ready: bool          # False = registered but not annotated yet (informational only)
    # How THIS paper labels its multiple-choice options, and therefore how its
    # answer key is written: "letters" (A/B/C/D) or "digits" (1/2/3/4).
    #
    # prompts.py never needs this -- it tells the model to answer "in the exact
    # form the choices are labeled in the image" and stays label-agnostic. The
    # MathTypes prompt cannot: its select_answer step takes an explicit
    # `choices` dict, so the template has to name the labels, and it named
    # A/B/C/D unconditionally. On CSIR-NET, whose keys are 1/2/3/4, that made
    # every cell ungradeable -- the comparator matches label tokens exactly, so
    # {D} never equalled {4} and graded accuracy was pinned at 0.0% across 240
    # cells regardless of how the model reasoned. See
    # jee_eval_runner.option_label_set().
    option_labels: str = "letters"


# Every exam this runner CAN evaluate. All are enabled by default in
# DEFAULT_EXAMS -- revoke one at a time with --exclude-exams, e.g.
# `--exclude-exams brazil_ita` while ITA annotation is still in progress.
# `ready` is purely informational (shown in --dry-run output); it does not
# gate anything -- an exam with zero annotated records just contributes
# zero questions, so leaving ITA enabled today costs nothing.
#
# Cambridge STEP II/III is set aside for now (per user instruction) and
# deliberately NOT registered here -- exam_annotator/ still supports
# annotating it, but this eval runner only covers what was asked for. Adding
# it back later is one line: papers.py already carries its PaperInfo
# entries, nothing else needs to change.
EXAMS: dict[str, ExamSpec] = {
    "cmi_entrance_msc_phd": ExamSpec("cmi_entrance_msc_phd", "CMI Entrance MSc/PhD", ready=True),
    # CSIR-NET is the ONLY exam here that numbers its options; every other
    # paper letters them. Verified against the published papers and against
    # all 480 annotated keys, which are digits without exception.
    "csir_net": ExamSpec("csir_net", "CSIR-NET Mathematical Sciences", ready=True,
                         option_labels="digits"),
    "oxford_tmua": ExamSpec("oxford_tmua", "Oxford TMUA", ready=True),
    "brazil_ime": ExamSpec("brazil_ime", "Brazilian IME", ready=True),
    "brazil_ita": ExamSpec("brazil_ita", "Brazilian ITA", ready=False),  # annotation in progress
}
SUPPORTED_EXAMS = list(EXAMS.keys())
DEFAULT_EXAMS = list(EXAMS.keys())  # all enabled by default; revoke via --exclude-exams


def resolve_exams(include: "list[str] | None", exclude: "list[str] | None") -> "list[str]":
    """`include` defaults to every known exam; `exclude` (the "revoke" flag)
    removes from whatever `include` resolved to. Raises on an unknown key
    so a typo'd exam name fails loudly instead of silently evaluating zero
    questions for it."""
    base = include if include is not None else list(DEFAULT_EXAMS)
    for key in base:
        if key not in EXAMS:
            raise SystemExit(f"unknown exam '{key}'. Known: {SUPPORTED_EXAMS}")
    excl = set(exclude or [])
    for key in excl:
        if key not in EXAMS:
            raise SystemExit(f"unknown exam to exclude '{key}'. Known: {SUPPORTED_EXAMS}")
    return [k for k in base if k not in excl]


def fingerprint_for(litellm_id: str) -> str:
    """Hash of (PROMPT_VERSION, prompts.py source, scoring.py source, model
    id). A result cell whose stored fingerprint doesn't match this is stale
    -- reported by default, only re-run with --refresh."""
    h = hashlib.sha256()
    h.update(PROMPT_VERSION.encode())
    for fname in ("prompts.py", "scoring.py"):
        h.update((Path(__file__).resolve().parent / fname).read_bytes())
    # Canonical, so a Qwen cell served by OpenRouter fingerprints the same as
    # one served by Groq (see ROUTE_ALIASES).
    h.update(canonical_litellm_id(litellm_id).encode())
    return h.hexdigest()[:16]


def load_json(path: "Path | str") -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json_atomic(path: "Path | str", data: Any) -> None:
    """Write via temp file + os.replace so a crash mid-write never leaves a
    corrupt/truncated result cell."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}.{id(data)}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, path)
