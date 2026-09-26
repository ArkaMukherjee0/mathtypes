"""Central configuration for the CSIR-NET baseline eval: model registry,
paths, and the prompt-fingerprint used to detect stale result cells.

This is a plain "ask the model for a final answer, score against the
official answer key" benchmark — no MathTypes type system exists yet for
this syllabus, so there is no compile/verify loop here (contrast
`pipeline/` and `eval/jee-adv-evals/`, which do have one). It's meant to be
the pre-MathTypes baseline this syllabus's future type system gets measured
against.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent  # mathtypes_v0.2.0/
ANNOTATIONS_ROOT = BASE_DIR / "annotations"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Bump this to invalidate every cached result (forces --refresh-eligible
# staleness) after an intentional prompt/scoring-semantics change. The
# fingerprint also hashes prompts.py's source, so most prompt edits are
# caught automatically — this is for changes that don't touch that file
# (e.g. a scoring-rule change in scoring.py). It does NOT hash a model's
# max_tokens or the run tag/index below -- those are namespaced by the
# results-tree path instead (see run_eval.result_path), so a token-budget
# change inside an already-used run tag is the one case this bump is for.
PROMPT_VERSION = "2.0.0"

# The active run generation. Bump this by hand (never silently) whenever you
# start a new statistically-independent batch of runs -- a token-budget
# change, a prompt variant, a temperature sweep, a MathTypes-vs-baseline
# comparison. "run-v1" is the original 8000-max-tokens generation (see
# migrate_results.py); it truncated ~1/3 of responses before a "Final
# Answer:" line ever appeared, which read as near-zero difficulty rather
# than the token-budget artifact it was. "run-v2" removes the budget and is
# the generation the CSIR-NET hard subset is actually built from.
CURRENT_RUN_TAG = "run-v2"

DEFAULT_TEMPERATURE = 0.0


@dataclass(frozen=True)
class ModelSpec:
    slug: str                  # short id used in file paths / CLI args
    litellm_id: str            # passed to litellm.completion(model=...)
    display_name: str
    provider: str               # "gemini" | "groq" -> selects the API-key pool (see keys.py)
    max_tokens: "int | None" = None  # None = no cap passed to litellm at all (provider's own ceiling applies)


# litellm ids as confirmed by the user (post-cutoff model releases —
# not independently verifiable against litellm's own registry here).
#
# max_tokens: deliberately uncapped (None) for both Gemini models -- the
# original DEFAULT_MAX_TOKENS=8000 global cap was truncating a large
# fraction of responses mid-reasoning before they ever emitted a "Final
# Answer:" line, which scored as `no_answer` and masqueraded as near-total
# accuracy rather than the token-budget bug it was. Groq mandates an
# explicit cap for qwen-3-6-27b, so that one keeps a (much larger) ceiling.
MODELS: dict[str, ModelSpec] = {
    "gemma-4-31b": ModelSpec(
        slug="gemma-4-31b",
        litellm_id="gemini/gemma-4-31b-it",
        display_name="Gemma 4 31B",
        provider="gemini",
        max_tokens=None,
    ),
    "gemma-4-26b-a4b": ModelSpec(
        slug="gemma-4-26b-a4b",
        litellm_id="gemini/gemma-4-26b-a4b-it",
        display_name="Gemma 4 26B A4B",
        provider="gemini",
        max_tokens=None,
    ),
    "qwen-3-6-27b": ModelSpec(
        slug="qwen-3-6-27b",
        litellm_id="groq/qwen/qwen3.6-27b",
        display_name="Qwen 3.6 27B",
        provider="groq",
        max_tokens=16384,  # Groq mandates an explicit cap; this is its ceiling, not a soft default
    ),
}

DEFAULT_MODEL_SLUGS = list(MODELS.keys())

# Numbered env vars per provider: GEMINI_API_KEY_1, GEMINI_API_KEY_2, ...
# and GROQ_API_KEY_1, GROQ_API_KEY_2, ... (see keys.py for discovery).
PROVIDER_KEY_ENV_PREFIX = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
}

PAPERS = ["csir_net_2024", "csir_net_2025"]
LANGUAGES = ["English", "Hindi"]


def fingerprint_for(litellm_id: str) -> str:
    """Hash of (PROMPT_VERSION, prompts.py source, model id). A result cell
    whose stored fingerprint doesn't match this is stale — reported by
    default, only re-run with --refresh (mirrors pilot/run_pilot.py)."""
    h = hashlib.sha256()
    h.update(PROMPT_VERSION.encode())
    prompts_path = Path(__file__).resolve().parent / "prompts.py"
    h.update(prompts_path.read_bytes())
    h.update(litellm_id.encode())
    return h.hexdigest()[:16]


def load_json(path: Path | str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json_atomic(path: Path | str, data: Any) -> None:
    """Write via temp file + os.replace so a crash mid-write (or two workers
    somehow racing, though task->file mapping is 1:1 so that shouldn't
    happen) never leaves a corrupt/truncated result cell."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}.{id(data)}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, path)
