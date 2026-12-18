"""
MathTypes JEE Advanced Evaluation Runner

Runs LLMs through the MathTypes pipeline on JEE Advanced Mathematics problems.

Problem Loading:
  - hard: Loads image_filename from CSV, joins against combined CSV
  - full: Loads all Math rows from combined CSV

Features:
  - Multi-run support with aggregation (mean, std, CI)
  - Image question support (base64 encoding for vision models)
  - Correction loop with formal compiler feedback
  - MCQ-Single, MCQ-Multiple (select_answer_multiple), Numerical support

Usage:
    # JEE-hard set, single run
    python jee_eval_runner.py --model openai/gpt-5 --mode hard

    # JEE-full math, 3 runs
    python jee_eval_runner.py --model openai/gpt-5 --mode full --num-runs 3

    # Multiple models, dry run
    python jee_eval_runner.py --model openai/gpt-5 --model gemini/gemma-4-31b-it \\
        --mode hard --num-runs 1 --dry-run

Environment:
    GOOGLE_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, etc.
"""

import ast
import io
import json
import logging
import os
import sys
import re
import threading
import time
import math
import shutil
import argparse
import traceback
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

try:
    from litellm import completion
    HAS_LITELLM = True
except ImportError:
    HAS_LITELLM = False
    print("WARNING: litellm not installed. Install with: pip install litellm")

import litellm

# The shared-endpoint capacity gate (see mathtypes_v0.2.0/exam_eval/capacity.py),
# which exam_eval/llm.py also calls through, so all three runners behave
# identically when NVIDIA NIM's pool is full. hardset_mathtypes_runner.py puts
# mathtypes_v0.2.0/ on sys.path before importing this module; add it here too
# so `python jee_eval_runner.py` standalone gets the same behavior.
_MATHTYPES_ROOT = Path(__file__).resolve().parent.parent.parent / "mathtypes_v0.2.0"
if str(_MATHTYPES_ROOT) not in sys.path:
    sys.path.insert(0, str(_MATHTYPES_ROOT))
from exam_eval import capacity
from exam_eval import config as ee_config  # VERTEX_PROJECT / VERTEX_LOCATION, shared with the other two runners

# Register unmapped models with $0 cost to prevent cost-calculation exceptions
# propagating out of completion() for models not in LiteLLM's price list.
_CUSTOM_MODEL_COSTS = {
    "nvidia_nim/qwen/qwen3.5-122b-a10b": {
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "litellm_provider": "nvidia_nim",
        "mode": "chat",
        "max_tokens": 131072,
    },
    # glm-5.3-flash: an OVERRIDE, not a $0 stub like the entry above.
    # litellm DOES know this model, but its table says $0.15/M input and
    # $0.50/M output -- exactly 2x the $0.075/$0.25 this account is actually
    # billed at. Left unoverridden, completion_cost() would double-count
    # every glm call. If OpenRouter's public price and ours ever agree,
    # delete this entry rather than maintaining a second copy of the truth.
    "openrouter/z-ai/glm-5.3-flash": {
        "input_cost_per_token": 0.075 / 1_000_000,
        "output_cost_per_token": 0.25 / 1_000_000,
        "litellm_provider": "openrouter",
        "mode": "chat",
        "supports_vision": True,
    },
    # openrouter/deepseek/deepseek-v4.1-flash is NOT listed: litellm already
    # prices it at $0.15/M in, $0.60/M out, which matches what we are billed.
    #
    # muse-spark IS listed here because litellm only knows it under the bare
    # "meta/muse-spark-1.3-contributor" key, which get_llm_provider cannot
    # route -- the id we actually call (openrouter/meta/...) carries no price,
    # so completion_cost() would return 0 for every call without this.
    # Qwen via OpenRouter, at this account's billed rates (2026-09-24).
    "openrouter/qwen/qwen3.6-27b": {
        "input_cost_per_token": 0.30 / 1_000_000,
        "output_cost_per_token": 2.00 / 1_000_000,
        "litellm_provider": "openrouter",
        "mode": "chat",
        "supports_vision": True,
    },
    "openrouter/qwen/qwen3.8-27b": {
        "input_cost_per_token": 0.10 / 1_000_000,
        "output_cost_per_token": 1.80 / 1_000_000,
        "litellm_provider": "openrouter",
        "mode": "chat",
        "supports_vision": True,
    },
    "openrouter/meta/muse-spark-1.3-contributor": {
        "input_cost_per_token": 0.10 / 1_000_000,
        "output_cost_per_token": 0.20 / 1_000_000,
        "litellm_provider": "openrouter",
        "mode": "chat",
        "supports_vision": True,
    },
    # Gemini 3.8 Flash: priced by the user at $0.75/M in, $3.75/M out. Listed
    # here for the same reason muse-spark is -- litellm has no entry for the id
    # we would call, so completion_cost() would return 0 for every call and the
    # ablation's spend would silently read as free.
    "openrouter/google/gemini-3.8-flash": {
        "input_cost_per_token": 0.75 / 1_000_000,
        "output_cost_per_token": 3.75 / 1_000_000,
        "litellm_provider": "openrouter",
        "mode": "chat",
        "supports_vision": True,
    },
    # Free tier, so $0 is the true price rather than a placeholder -- but the
    # entry still has to exist: litellm does not know this id at all, and an
    # unpriced model makes completion_cost() raise out of completion() itself
    # (the reason this dict exists). supports_vision is left UNSET rather than
    # asserted: it is a stealth listing, we have no capability data for it, and
    # every question in this eval is an image. Smoke-test before trusting it.
    "openrouter/stealth/union-alpha": {
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "litellm_provider": "openrouter",
        "mode": "chat",
    },
    # Gemini 3.8 Flash via Vertex AI direct (distinct route from the
    # OpenRouter entry above -- see exam_eval/config.py's "gemini-3.8-flash"
    # slug). Same PLACEHOLDER price as that entry pending Vertex's own list
    # price for this model; Vertex and OpenRouter are not guaranteed to bill
    # the same rate, so replace this once real Vertex spend is observed.
    "vertex_ai/gemini-3.8-flash": {
        "input_cost_per_token": 0.75 / 1_000_000,
        "output_cost_per_token": 3.75 / 1_000_000,
        "litellm_provider": "vertex_ai",
        "mode": "chat",
        "supports_vision": True,
    },
}
litellm.register_model(_CUSTOM_MODEL_COSTS)

import prompt_variants
from generate_prompt import (
    REGISTRY_PATH,
    generate_system_prompt,
    generate_correction_prompt,
    comment_budget,
)
from jee_data import (
    HARD_CSV_DEFAULT,
    COMBINED_CSV_DEFAULT,
    check_answer,
    encode_image_base64,
    load_hard_problems,
    load_full_problems,
    make_qid_slug,
)

RESULTS_DIR = str(Path(__file__).resolve().parent / "results")
DEBUG_MODE = False
TIME_VALUE = 10
DEBUG_LOG = None
DEBUG_LOG_HANDLER = None
# TEMPERATURE = 0.7
MAX_TOKENS = 128134


def _debug_write(text):
    if DEBUG_LOG is not None:
        DEBUG_LOG.write(text + "\n")
        DEBUG_LOG.flush()


# ===================================================================
# THREAD-SAFE STDOUT CAPTURE
# ===================================================================
# compile_mt has to capture what verify_annotation/print_report write to
# stdout, and used contextlib.redirect_stdout for it. That swaps the GLOBAL
# sys.stdout, which breaks as soon as two problems are solved concurrently:
# another thread's progress line lands inside this thread's compile buffer,
# and two overlapping redirects restore in the wrong order -- leaving
# sys.stdout pointing at a dead StringIO for the rest of the run.
#
# capture_stdout is the same idea made per-thread. sys.stdout becomes a proxy
# that routes each thread's writes to that thread's own buffer stack (nesting,
# so a compile capture inside a whole-problem capture unwinds into the outer
# buffer) and falls through to the real stream for threads capturing nothing.
# Single-threaded behaviour is unchanged.

_STDOUT_PROXY = None
_STDOUT_PROXY_LOCK = threading.Lock()


class _ThreadRoutedStdout:
    def __init__(self, real):
        self._real = real
        self._local = threading.local()

    def _stack(self):
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = self._local.stack = []
        return stack

    def write(self, text):
        stack = self._stack()
        return (stack[-1] if stack else self._real).write(text)

    def flush(self):
        if not self._stack():
            self._real.flush()

    def __getattr__(self, name):
        return getattr(self._real, name)


@contextmanager
def capture_stdout(buffer=None):
    """Route this thread's stdout into `buffer` (a fresh StringIO if omitted)."""
    global _STDOUT_PROXY
    with _STDOUT_PROXY_LOCK:
        if _STDOUT_PROXY is None:
            _STDOUT_PROXY = _ThreadRoutedStdout(sys.stdout)
            sys.stdout = _STDOUT_PROXY
    stack = _STDOUT_PROXY._stack()
    buffer = io.StringIO() if buffer is None else buffer
    stack.append(buffer)
    try:
        yield buffer
    finally:
        stack.pop()


# ===================================================================
# PROMPT CONSTRUCTION
# ===================================================================

# Option labels, per the labelling style a paper uses. JEE Advanced, TMUA,
# CMI, IME and ITA letter their choices; CSIR-NET numbers them.
_OPTION_LABELS = {
    "letters": ("A", "B", "C", "D"),
    "digits": ("1", "2", "3", "4"),
}


def option_label_set(problem):
    """The four option labels to ask THIS problem's answer in.

    This template used to say "(A, B, C, D)" unconditionally. CSIR-NET numbers
    its options and its answer key is written 1/2/3/4, so the model dutifully
    answered `D` against a key of `4` -- and since the SingleLetter/MultiLetter
    comparator matches label tokens exactly (correctly: it cannot assume a
    paper's Nth option is the same as another paper's Nth), every CSIR cell
    scored wrong. 240 cells, 0.0% graded accuracy, independent of the
    reasoning. exam_eval/prompts.py never had this bug because it can stay
    label-agnostic ("answer in the exact form the choices are labeled in the
    image"); the MathTypes template cannot, because select_answer takes an
    explicit `choices` dict that has to be spelled out.

    Resolution order: the problem's own `option_labels`, else the exam
    registry, else -- for a corpus row that predates the field -- the SHAPE of
    the answer key. The key-shape fallback only ever reads the key's labelling
    style, never which option it names, so it does not leak the answer into
    the prompt.
    """
    style = (problem or {}).get("option_labels")
    if not style:
        try:
            from exam_eval import config as ee_config
            spec = ee_config.EXAMS.get((problem or {}).get("exam", ""))
            style = spec.option_labels if spec else None
        except Exception:
            style = None
    if not style:
        key = str((problem or {}).get("answer", "") or "")
        toks = [t.strip() for t in re.split(r"[,\s]+", key) if t.strip()]
        style = "digits" if toks and all(t.isdigit() for t in toks) else "letters"
    return _OPTION_LABELS.get(style, _OPTION_LABELS["letters"])


def build_user_message(problem, skip_images=False, registry=None):
    """Build the user message for a problem, always including the image.

    `question_type` drives which terminal DSL call the model is told to
    close with -- originally just the four JEE Advanced values
    (MCQ-Single/MCQ-Multiple/Numerical/Matching). "Expression" was added
    for exam_eval-sourced hard-subset rows (CMI/CSIR-NET/TMUA/IME/ITA use
    answer_format, not JEE's question_type vocabulary -- see
    hardset_mathtypes_runner.py's format-to-question_type mapping): a
    closed-form-expression answer, not multiple choice, so it closes the
    same way Numerical does (no select_answer terminal) rather than a new
    terminal type.

    `source_label` generalizes what was a hardcoded "Source: JEE Advanced"
    line so this same builder works for both corpora; problems that don't
    set it keep the original JEE Advanced default.
    """
    # Terminal-step instructions name type ids, and the registry-size ablation
    # runs this same builder against registries that do not have them: at the
    # smallest rung neither `evaluate_expression` nor `solve_linear` exists, so
    # the unmodified text tells the model to emit a semantic error. `_terminal`
    # names whichever terminals the registry in hand actually provides.
    #
    # Opt-in, exactly like generate_prompt's system-prompt adaptation: it fires
    # only for a registry carrying `size_ablation`, which nothing but
    # build_subset_registries.py writes. For every production registry this is
    # a no-op and the text below is unchanged, so no published number moves.
    _ablating = bool((registry or {}).get("size_ablation"))
    _have = set((registry or {}).get("types", {}))

    def _terminal(original, preferred, fallbacks=(), what="the final value",
                  mid_sentence=False):
        """`original` verbatim unless the ablation removed a type it names.

        Returning the original sentence rather than rebuilding it is what keeps
        the production prompt byte-identical -- a reworded instruction that
        means the same thing is still a changed prompt, and every stored result
        was produced under this exact wording.
        """
        if not _ablating:
            return original
        usable = [t for t in list(preferred) + list(fallbacks) if t in _have]
        if usable:
            body = "use " + " or ".join(usable[:2]) + " for the final computation."
        else:
            # No registered terminal fits. Say what the last step must CARRY
            # rather than repeating the sentence above about what it produces.
            body = "carry " + what + " as the last step's claimed_result."
        # The Expression branch splices this into the middle of a sentence
        # ("...produce that expression -- <here>"), so it must not be
        # capitalised there.
        return body if mid_sentence else body[0].upper() + body[1:]

    def _no_select():
        """The 'do NOT use select_answer' clause, dropped when it does not exist."""
        if _ablating and "select_answer" not in _have:
            return ""
        return "Do NOT use select_answer — "

    slug = make_qid_slug(problem)
    qt = problem.get("question_type", "MCQ-Single")
    language = problem.get("language", "English")
    section_instructions = problem.get("section_instructions", "")
    image_path = problem.get("image_path_abs", "")
    source_label = problem.get("source_label", "JEE Advanced")

    text = (
        f"Problem ID: {slug}\n"
        f"Source: {source_label}\n"
        f"Language: {language}\n"
        f"Question Type: {qt}\n"
    )

    if section_instructions:
        text += f"\nSection Instructions:\n{section_instructions}\n"

    if qt == "MCQ-Multiple":
        la, lb, lc, ld = option_label_set(problem)
        text += (
            "\nThe question is shown in the image above.\n\n"
            f"ONE OR MORE of the four options ({la}, {lb}, {lc}, {ld}) may be correct.\n"
            f"The options are labelled {la}, {lb}, {lc}, {ld} in the image -- use those exact "
            "labels in your answer, not any other labelling.\n"
            "Evaluate each option individually, then end your solution with:\n"
            f"  select_multiple_answers(results: \"{{'{la}': 'True/False', '{lb}': 'True/False', "
            f"'{lc}': 'True/False', '{ld}': 'True/False'}}\", claimed_result: \"['{la}', '{lc}']\")\n"
            "\nWrite your solution as MathTypes code. Output ONLY the .mt code."
        )
    elif qt == "Numerical":
        text += (
            "\nThe question is shown in the image above.\n\n"
            "This is a Numerical question. Your final step must produce the numerical answer.\n"
            f"{_terminal('Use evaluate_expression or solve_linear for the final computation.', ('evaluate_expression', 'solve_linear'), ('solve_polynomial', 'substitute_value'), 'the numerical answer')}\n"
            f"{_no_select()}end with the step that produces the final value.\n"
            "\nWrite your solution as MathTypes code. Output ONLY the .mt code."
        )
    elif qt == "Expression":
        text += (
            "\nThe question is shown in the image above.\n\n"
            "This question expects a closed-form mathematical expression as the answer "
            "(not multiple choice, not a single number).\n"
            "Your final step must produce that expression -- "
            f"{_terminal('use evaluate_expression, rewrite_expression, or solve_linear/solve_polynomial for the final computation.', ('evaluate_expression', 'rewrite_expression', 'solve_linear', 'solve_polynomial'), (), 'the final expression', mid_sentence=True)}\n"
            f"{_no_select()}end with the step whose claimed_result IS the final expression.\n"
            # Some questions filed under this format do not ask for an expression
            # at all -- they ask whether something holds ("Is S a PID?", "Is the
            # statement true?") and are keyed Yes/No/True/False. Without this the
            # instruction above steers the model into answering with the
            # mathematics it derived instead of the determination asked for, and
            # the answer is graded against a one-word key it never states.
            "\nIf the question instead asks you to DECIDE something -- whether a "
            "statement is true, whether an object has a property -- the answer is "
            "that determination, not an expression. In that case end with:\n"
            "  state_verdict(proposition: \"...\", verdict: \"Yes|No|True|False\", "
            "basis: \"...\", claimed_result: \"Yes\")\n"
            "using the same wording the question uses (Yes/No for a question about "
            "an object, True/False for a question about a statement).\n"
            "\nWrite your solution as MathTypes code. Output ONLY the .mt code."
        )
    else:
        # MCQ-Single and Matching
        la, lb, lc, ld = option_label_set(problem)
        text += (
            "\nThe question is shown in the image above.\n\n"
            f"ONLY ONE of the four options ({la}, {lb}, {lc}, {ld}) is correct.\n"
            f"The options are labelled {la}, {lb}, {lc}, {ld} in the image -- use those exact "
            "labels in your answer, not any other labelling.\n"
            "End your solution with:\n"
            f"  select_answer(result: \"...\", choices: \"{{'{la}': '...', '{lb}': '...', "
            f"'{lc}': '...', '{ld}': '...'}}\", claimed_result: \"{la}\")\n"
            "\nWrite your solution as MathTypes code. Output ONLY the .mt code."
        )

    if not skip_images and image_path:
        img_data, media_type = encode_image_base64(image_path)
        if img_data:
            return [
                {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{img_data}"}},
                {"type": "text", "text": text},
            ]

    return text


# ===================================================================
# CODE EXTRACTION & COMPILATION
# ===================================================================

# Static fallback keyword list -- kept for when extract_mt_code is called
# without a registry (used to be the ONLY list, and was missing several
# real type ids: apply_integral_reflection, add_integral_equations,
# apply_integral_substitution, rewrite_equation, round_expression, ... --
# any response starting cold with one of those, unfenced, would never
# have flipped in_code=True). Pass `registry` to derive the full, current
# type-id set instead of relying on this list ever being kept in sync by
# hand.
_STATIC_MT_KEYWORDS = (
    '@', '#', '<thought>', 'solve_linear', 'substitute_value',
    'substitute_into', 'evaluate_expression', 'rewrite_expression',
    'extract_coefficients', 'extract_term', 'extract_line',
    'apply_theorem', 'select_answer', 'factor_polynomial',
    'rearrange_equation', 'translate_to_formal', 'informal_step',
    'select_answer_multiple', 'evaluate_integral_equation', 'assign_variable',
    'solve_polynomial',
)

# Reasoning models (qwen-3-6-27b, nemotron-...-reasoning) write their native
# chain-of-thought as a literal <think>...</think> block INSIDE the message
# content (Groq/NIM don't always split it into a separate reasoning_content
# field the way call_llm's extract_text hopes) -- confirmed by inspecting
# results_hardset_mathtypes/mt-hardset-pp/qwen-3-6-27b's actual pass1.mt
# files, which contained raw prose like "<think>\nThe problem asks for..."
# as if it were code. That block must never be handed to the .mt lexer.
_THINK_BLOCK_RE = re.compile(r'<think>.*?</think>', re.DOTALL | re.IGNORECASE)


def extract_mt_code(response_text, registry=None):
    """Extract .mt code from LLM response."""
    text = _THINK_BLOCK_RE.sub('', response_text).strip()

    # Any fence language tag is accepted, not a fixed whitelist -- was
    # `(?:mt|mathtypes|python)?`, which silently failed to recognize
    # ```math (qwen-3-6-27b's actual, very reasonable choice of tag for a
    # MATH dsl): the literal word "math" leaked into line 1 of the
    # "extracted" code instead of being consumed as the fence tag, shifting
    # every real line down by one and corrupting the parse from the top.
    fenced = re.findall(r'```(?:\w+)?\s*\n?(.*?)```', text, re.DOTALL)
    if fenced:
        return max(fenced, key=len).strip()

    # Strip bare language prefix when model omits backtick fences entirely
    for _prefix in ('python', 'mathtypes', 'mt', 'math'):
        if text.startswith(_prefix + '\n'):
            text = text[len(_prefix) + 1:].strip()
            break

    mt_keywords = set(_STATIC_MT_KEYWORDS)
    if registry is not None:
        mt_keywords.update(registry.get("types", {}).keys())

    lines = text.split('\n')
    mt_lines = []
    in_code = False
    for line in lines:
        stripped = line.strip()
        if any(stripped.startswith(kw) for kw in mt_keywords):
            in_code = True
        if in_code:
            mt_lines.append(line)

    if mt_lines:
        return '\n'.join(mt_lines).strip()

    return text


# The .mt DSL lexer/parser engine. Lives in mathtypes-v0.1.0/ (not a valid
# Python package name -- hyphenated -- so it can't be `import
# mathtypes.compiler`; this used to be a real "mathtypes" directory before
# it was renamed, and every `from mathtypes.compiler import ...` call site
# broke silently until now). The compiler is registry-schema-agnostic
# (analyze() just reads whatever registry dict it's handed), so we add its
# directory to sys.path and import the bare modules.
#
# The VERIFIER, however, is no longer taken from here -- see below.
_MATHTYPES_ENGINE_DIR = str(Path(__file__).resolve().parent.parent.parent / "mathtypes-v0.1.0")
if _MATHTYPES_ENGINE_DIR not in sys.path:
    sys.path.insert(0, _MATHTYPES_ENGINE_DIR)

# Verification comes from mathtypes_v0.2.0/pipeline/verifier.py, NOT from
# mathtypes-v0.1.0/verifier.py, because pipeline/verifier.py is the engine
# every live registry is actually authored against. The annotation pipeline
# grows a registry by staging proposals whose verify.method must exist in
# THAT file's STRATEGY_TABLE (pipeline/promote_verify_method.py is the
# explicit gate), so a registry can and does name methods v0.1.0's table has
# never heard of.
#
# v0.1.0's build_verifier_dispatch does not fail loudly on one of those. It
# installs a stub returning (None, "Unknown verification method '<m>'"),
# which verify_step maps to ERROR -- indistinguishable, in a result.json,
# from the model having written a genuinely unverifiable step. Measured
# against the live registries at the time of this change, the number of
# types whose every use was being scored that way:
#
#     jee_advanced      7 / 24 types     (6 methods missing)
#     oxford_tmua      10 / 26 types     (9 methods missing)
#     cmi               8 / 22 types     (8 methods missing)
#     csir_net          7 / 21 types     (7 methods missing)
#     brazil_ita_ime    6 / 19 types     (6 methods missing)
#
# so this was never TMUA-specific -- TMUA is just where it got noticed,
# being the first registry whose audit also introduced `absorbed` type
# aliases and `theorem_demotions`, two more mechanisms v0.1.0's dispatch
# and verify_theorem_lookup predate entirely and silently mis-score.
#
# The swap is safe in the direction that matters: pipeline/verifier.py's
# STRATEGY_TABLE is a strict superset of v0.1.0's for every method any live
# registry names. The one method v0.1.0 has and it doesn't
# (`assign_variable_eval`) is referenced by zero types across all five
# registries. Signatures ((inputs, claimed_result, registry)) and return
# conventions (True/False/None/'UNVERIFIED') are identical in both files, so
# nothing downstream of verify_annotation changes shape.
#
# NOTE: this does change verification behavior for JEE Advanced runs too,
# not just the newer exams -- the 7 affected JEE types above stop being
# auto-ERRORs, and the shared methods run pipeline/verifier.py's newer
# implementations. Results produced before this change are therefore NOT
# comparable cell-for-cell with results produced after it under the same
# run tag.
_MATHTYPES_V2_DIR = str(Path(__file__).resolve().parent.parent.parent / "mathtypes_v0.2.0")
if _MATHTYPES_V2_DIR not in sys.path:
    sys.path.insert(0, _MATHTYPES_V2_DIR)


# compiler.py's lexer matches `<thought>...</thought>` with
# `re.match(r'<thought>(.*?)</thought>', line, re.DOTALL)` applied PER
# SOURCE LINE (compiler.py:81) -- DOTALL only affects whether `.` inside
# the captured group can span newlines WITHIN one already-selected line
# string; it does nothing if the closing tag is on a *later* line, since
# that whole span was never handed to the regex as one string. A verbose/
# reasoning model's <thought>...</thought> commonly spans several lines
# (confirmed: qwen-3-6-27b's actual output), which the lexer then can't
# recognize at all -- the content falls through as unlexed prose and the
# parser chokes on the first word it hits ("Expected LPAREN, got
# IDENTIFIER('problem')"). Collapsing every <thought> span onto one line
# before lexing fixes this without touching compiler.py itself.
_THOUGHT_SPAN_RE = re.compile(r'<thought>(.*?)</thought>', re.DOTALL | re.IGNORECASE)


def _collapse_multiline_thoughts(mt_code: str) -> str:
    return _THOUGHT_SPAN_RE.sub(
        lambda m: '<thought>' + ' '.join(m.group(1).split()) + '</thought>',
        mt_code,
    )


# ===================================================================
# DERIVATION GROUNDING
# ===================================================================
# `coverage` is (total_steps - unverified) / total_steps -- a RATIO, blind to
# how much mathematical work each step does. A derivation that does its
# reasoning in `#` comments and emits one `evaluate_expression(expr: "4 + 4")`
# scores coverage 1.0, verdict CORRECT, and never triggers the correction loop:
# the verifier confirms 4+4=8 and has nothing to complain about. The
# mathematics that was actually wrong never entered the type system at all.
#
# Measured on the audited JEE/CMI/IME/ITA runs, qwen-3-8-27b (terser than
# qwen-3-6-27b by ~2x in raw reasoning tokens) collapsed to <=2 typed steps on
# 15-29% of cells against qwen-3-6-27b's 1-5%, and put 2-2.5x more of its .mt
# source into comments -- which is how a model that BEATS qwen-3-6-27b on the
# CoT baseline ends up at a third of its MathTypes accuracy.
#
# The gate below is deliberately conservative. Rules that merely detect "few
# steps" or "no symbolic step" were measured against the corpus first and
# rejected: "no step with a free symbol" fires on 15.2% of JEE/qwen-3-6-27b
# cells that are 87.5% CORRECT -- forcing a correction there destroys good
# work. Requiring BOTH collapse AND comment-heaviness fires on 0.0% of
# JEE/qwen-3-6-27b, 0.6%/2.5% of IME/ITA qwen-3-6-27b (and those cells are 0%
# accurate, so no good work is lost), while catching 6.7-12.5% of qwen-3-8-27b.
COLLAPSE_MAX_STEPS = 2
COLLAPSE_MIN_COMMENT_SHARE = 0.25

# Whether `vacuous` costs the pass its CORRECT verdict and so spends a
# correction attempt. On by default: a derivation the engine could not check is
# not a MathTypes success, and the whole point is to push that work back into the
# type system. Switchable because it is not free -- a cell that collapsed and
# was nonetheless RIGHT (nemotron does this on ~11% of its JEE cells, and those
# are ~86% correct) gets re-derived, and since the loop keeps the LAST pass,
# a lucky right answer can be replaced by a worse grounded one. Turn it off to
# ablate this change against the runs that predate it.
GROUNDING_GATE = True

# Whether exceeding generate_prompt.comment_budget() costs the pass its CORRECT
# verdict. OFF by default: the prompt states the budget either way, so the
# upstream half of the fix is always active, and this only decides whether a
# violation also spends a correction attempt. Leaving it advisory first lets a
# run report violation rates before the rule starts changing outcomes.
COMMENT_BUDGET_ENFORCED = False

# What a correction pass is told when the VERIFIER rejected the program
# (verdict INCORRECT: a step came back FAIL or ERROR). "diagnostic" (default,
# every published cell) shows the compiler/verifier output. "generic" is the
# control arm of paper/llm-reviews/TRIAGE.md C2: the same loop fires on the
# same verdicts, with the same budget, but the message says only that the
# program contains an error -- the one bit the loop leaks by firing at all --
# and withholds which step failed and why. Every other correction trigger
# (COMPILE_ERROR, UNGROUNDED, NO_ANSWER, OVER_COMMENT_BUDGET) keeps its own
# message: those describe the program's form, not the verifier's verdict on
# its mathematics, so replacing them would test something else.
FEEDBACK_MODE = "diagnostic"

GENERIC_CORRECTION = """Your MathTypes code contains at least one error. Here is your code:

## Your Code
```
{mt_code}
```

Re-check every step of your solution and fix any errors. Output ONLY the corrected .mt code — no explanations."""

_STEP_CALL_RE = re.compile(r'^\s*([a-z_]+)\s*\((.*)\)\s*$', re.M)
_PARAM_RE = re.compile(r'([a-z_]+)\s*:\s*"((?:[^"\\]|\\.)*)"')
_NUM_RE = re.compile(r'(?<![A-Za-z_])(\d+(?:\.\d+)?)')
_ALPHA_RE = re.compile(r'[A-Za-z_]+')
UNVERIFIABLE_TYPES = {"informal_step"}


def _parse_step_calls(mt_code):
    """[(type_id, {param: value}, claimed_result)] straight from .mt source.

    Deliberately source-level rather than IR-level: the grounding signal needs
    the comments, and the lexer has already thrown those away by IR time.
    """
    steps = []
    for m in _STEP_CALL_RE.finditer(mt_code):
        params = dict(_PARAM_RE.findall(m.group(2)))
        claimed = params.pop("claimed_result", "")
        steps.append((m.group(1), params, claimed))
    return steps


def _final_answer_is_unsourced(steps):
    """True when the last answer-bearing step is pure arithmetic over numeric
    literals that NO earlier step produced or consumed -- i.e. the model
    computed the answer somewhere the verifier cannot see and then asserted it.

    Reported, never fatal: on JEE/qwen-3-6-27b it fires on 1.9% of cells that
    are 100% correct (a legitimate one-shot arithmetic finish), so it is a
    diagnostic, not a gate.
    """
    answer_idx = [i for i, (t, _, _) in enumerate(steps) if t not in UNVERIFIABLE_TYPES]
    if not answer_idx:
        return False
    fi = answer_idx[-1]
    _type_id, params, _claimed = steps[fi]
    joined = " ".join(v for k, v in params.items() if k != "assignments")
    if not joined.strip() or not _NUM_RE.search(joined) or _ALPHA_RE.search(joined):
        return False
    literals = set(_NUM_RE.findall(joined))
    available = set()
    for _t, p, c in steps[:fi]:
        available |= set(_NUM_RE.findall(c or ""))
        for v in p.values():
            available |= set(_NUM_RE.findall(v or ""))
    return not (literals & available)


def analyze_derivation(mt_code):
    """Structural metrics for one .mt derivation, plus the `vacuous` gate.

    `vacuous` means the derivation collapsed to a couple of typed steps while
    the bulk of its content sits in comments: the type system was handed almost
    nothing to check. That is the one condition treated as a verdict-level
    failure, so the correction loop fires instead of blessing it.
    """
    steps = _parse_step_calls(mt_code)
    total_chars = max(len(mt_code), 1)
    lines = mt_code.splitlines()
    comment_lines = [l for l in lines if l.strip().startswith("#")]
    comment_chars = sum(len(l) for l in comment_lines)
    thought_chars = sum(len(m) for m in _THOUGHT_SPAN_RE.findall(mt_code))
    n_steps = len(steps)
    n_informal = sum(1 for t, _, _ in steps if t in UNVERIFIABLE_TYPES)
    comment_share = comment_chars / total_chars
    budget = comment_budget(n_steps)

    return {
        "n_steps": n_steps,
        "n_informal_steps": n_informal,
        "comment_share": round(comment_share, 4),
        "thought_share": round(thought_chars / total_chars, 4),
        "comment_lines": len(comment_lines),
        "comment_budget": budget,
        "over_comment_budget": len(comment_lines) > budget,
        "unsourced_final": _final_answer_is_unsourced(steps),
        "vacuous": (n_steps <= COLLAPSE_MAX_STEPS
                    and comment_share >= COLLAPSE_MIN_COMMENT_SHARE),
    }


def _over_budget_message(d):
    return (
        "COMMENT BUDGET EXCEEDED:\n"
        f"Your .mt source has {d['comment_lines']} `#` comment lines against "
        f"{d['n_steps']} typed step(s); the budget for that many steps is "
        f"{d['comment_budget']}.\n"
        "Comments are for restating the problem and labelling sections. The "
        "symbolic engine cannot read them, so any case analysis, enumeration or "
        "arithmetic you put there is reasoning nobody checks.\n"
        "Rewrite so that work happens in typed steps. Put the natural-language "
        "explanation of each step in its <thought> tag, which is what that tag "
        "is for."
    )


def _vacuous_derivation_message(d):
    return (
        "UNGROUNDED DERIVATION:\n"
        f"Your solution has only {d['n_steps']} typed step(s), while "
        f"{d['comment_share']*100:.0f}% of your .mt source is `#` comments.\n"
        "The reasoning that produced your answer is sitting in comments, where the "
        "symbolic engine cannot check any of it -- so verifying the steps you DID "
        "write proves almost nothing about whether your answer is right.\n"
        "Rewrite the derivation so that every inference you rely on is a typed "
        "step: each case, each count, each algebraic move. Comments may label "
        "sections, but must not carry the derivation itself."
    )


def compile_mt(mt_code, registry):
    """Compile and verify .mt code. Returns (ir, report, output_text)."""
    from compiler import (lex, parse, analyze, generate_ir, ParseError,
                          normalize_type_aliases)
    # Package-qualified, so this resolves to mathtypes_v0.2.0/pipeline/
    # verifier.py and never to the bare `verifier` module that sits next to
    # `compiler` in mathtypes-v0.1.0/ (both directories are on sys.path).
    from pipeline.verifier import verify_annotation, print_report

    mt_code = _collapse_multiline_thoughts(mt_code)

    try:
        tokens = lex(mt_code)
        try:
            program = parse(tokens)
        except ParseError as e:
            return None, None, f"PARSE ERROR: {e}"

        # Before analyze(), so a step the prompt named differently from the
        # registry compiles instead of dying as "Unknown type". See
        # compiler.TYPE_ALIASES for why this is a rewrite and not a fix to the
        # prompt alone -- the stored runs need it too.
        normalize_type_aliases(program, registry)

        errors = analyze(program, registry)
        error_msgs = []
        for e in errors:
            icon = 'ERROR' if e.severity == 'error' else 'WARNING'
            error_msgs.append(f"{icon} Step {e.step}: {e.message}")

        if any(e.severity == 'error' for e in errors):
            return None, None, "SEMANTIC ERRORS:\n" + "\n".join(error_msgs)

        ir = generate_ir(program)

        with capture_stdout() as output_buffer:
            report = verify_annotation(ir, registry, verbose=True)
            print_report(report)

        output_text = output_buffer.getvalue()
        if error_msgs:
            output_text = "\n".join(error_msgs) + "\n" + output_text

        # Structural grounding check. Runs on the SOURCE (not the IR) because
        # it needs the comments the lexer discards, and is attached to the
        # report so it reaches result.json and the aggregates.
        derivation = analyze_derivation(mt_code)
        report["derivation"] = derivation
        if derivation["over_comment_budget"] and COMMENT_BUDGET_ENFORCED:
            output_text = _over_budget_message(derivation) + "\n\n" + output_text
        if derivation["vacuous"]:
            output_text = _vacuous_derivation_message(derivation) + "\n\n" + output_text

        return ir, report, output_text

    except Exception as e:
        return None, None, f"COMPILATION ERROR: {e}\n{traceback.format_exc()}"


# ===================================================================
# LLM INTERACTION
# ===================================================================

# Per-model overrides for the three mid-size OSS models hardset_mathtypes_runner.py
# runs (litellm id -> max_tokens, mirroring exam_eval/config.py's ModelSpec
# table -- None means "uncapped", matching that file's note that a global
# token cap was previously found to truncate responses on some providers
# before a "Final Answer:"/terminal step ever appeared; qwen-3-6-27b is the
# one exception, since Groq mandates an explicit cap there). Any model NOT
# in this table keeps using the original global MAX_TOKENS, so existing
# JEE Advanced runs against other models are unaffected.
_MODEL_MAX_TOKENS_OVERRIDE = {
    # gemma-4-31b moved off Gemini-direct onto OpenRouter (exam_eval/config.py).
    # Capped, unlike the gemini/ entries below: litellm's price table reports
    # this OpenRouter endpoint's own ceiling as max_output_tokens=16384, so
    # this mirrors qwen-3.6-27b's Groq cap rather than the gemini/ "None =
    # uncapped" convention -- the provider enforces one either way.
    "openrouter/google/gemma-4-31b-it": 16384,
    "gemini/gemma-4-26b-a4b-it": None,
    "groq/qwen/qwen3.6-27b": 16384,
    "groq/qwen/qwen3.8-27b": 16384,
    # Same models via OpenRouter (exam_eval/config.py ROUTE_ALIASES): the cap
    # travels with the model, not the route, so every cell keeps one budget.
    "openrouter/qwen/qwen3.6-27b": 16384,
    "openrouter/qwen/qwen3.8-27b": 16384,
    "nvidia_nim/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning": None,
    "openrouter/z-ai/glm-5.3-flash": None,
    "openrouter/deepseek/deepseek-v4.1-flash": None,
    "openrouter/meta/muse-spark-1.3-contributor": None,
    "openrouter/stealth/union-alpha": None,
    "vertex_ai/gemini-3.8-flash": None,
}

# litellm model-id prefix -> numbered-key env prefix (see exam_eval/keys.py,
# whose GEMINI_API_KEY_1/GROQ_API_KEY_1/NVIDIA_NIM_API_KEY_1 convention this
# mirrors). Only consulted as a FALLBACK when the plain unnumbered env var
# (GEMINI_API_KEY, ...) isn't set, so this is purely additive -- an
# environment already relying on the plain var (this script's original
# behavior) is unaffected.
_PROVIDER_ENV_PREFIX_BY_MODEL_PREFIX = {
    "gemini/": ("GEMINI_API_KEY", "GEMINI_API_KEY_1"),
    "groq/": ("GROQ_API_KEY", "GROQ_API_KEY_1"),
    "nvidia_nim/": ("NVIDIA_NIM_API_KEY", "NVIDIA_NIM_API_KEY_1"),
    "openrouter/": ("OPENROUTER_API_KEY", "OPENROUTER_API_KEY_1"),
}


def _resolve_api_key(model: str):
    """Plain env var first (original behavior, zero regression risk), then
    that provider's numbered #1 key. Returns None (litellm's own default
    resolution applies) if neither is set or the model's provider isn't one
    of the three above."""
    for prefix, (plain_var, numbered_var) in _PROVIDER_ENV_PREFIX_BY_MODEL_PREFIX.items():
        if model.startswith(prefix):
            return os.environ.get(plain_var) or os.environ.get(numbered_var)
    return None


# Transient-error retry budget, mirroring exam_eval/llm.py's proven pattern
# (this file had none at all before -- a single RateLimitError failed the
# whole problem outright). Groq's qwen models in particular write very long
# <think> traces (6.5K-16.7K completion tokens/call observed), so a modest
# organization-level output-tokens-per-minute cap (e.g. 32000 OTPM) is
# routinely hit after just 2-3 calls -- this is an account/tier throughput
# limit, not a bug, and is expected to recur; retrying is the correct
# response, not something to "fix" away.
# How long a result-less question folder must have been untouched before the
# resume scan is willing to delete it as crash debris. Longer than the slowest
# plausible single question (4 correction passes of a slow reasoning model).
PARTIAL_FOLDER_GRACE_S = 900

TRANSIENT_RETRY_BUDGET = 4
TRANSIENT_BACKOFF_BASE = 2.0  # seconds; exponential fallback: 2, 4, 8, 16

# Two providers, two spellings, confirmed by real 429 bodies from each:
#   Groq (qwen):   "Please try again in 23.0925s."
#   Gemini (gemma): "Please retry in 8.587753319s." (free text) AND a
#                    structured `"retryDelay": "8s"` field in the same body
#                    (google.rpc.RetryInfo -- a protobuf Duration, always
#                    integer-or-decimal seconds + trailing "s", e.g. "34s").
# The original regex only matched Groq's "try again in" phrasing, so every
# Gemini 429 fell through to the generic exponential-backoff fallback
# instead of the provider-told exact wait -- observed directly: gemma's
# free-tier quota (16000 input tokens/minute) needing a 34s reset, but the
# exponential fallback only ever waits up to 16s before the retry budget
# is exhausted. Structured retryDelay is tried first (most reliable, a
# defined field rather than a prose sentence); free text is the fallback
# for providers/errors that don't include it.
_RATE_LIMIT_WAIT_RE = re.compile(
    r'retryDelay"?\s*:\s*"?([\d.]+)\s*s'
    r'|(?:try again in|retry in|retry after)\s+([\d.]+)\s*s',
    re.IGNORECASE,
)


def _rate_limit_wait_s(error_text: str, attempt: int) -> float:
    """Honor the provider's own stated wait when present (plus a small
    safety margin) instead of guessing with exponential backoff, which
    could either under- or over-wait."""
    m = _RATE_LIMIT_WAIT_RE.search(error_text)
    if m:
        return float(m.group(1) or m.group(2)) + 1.0
    return TRANSIENT_BACKOFF_BASE ** attempt


def call_llm(model, messages, api_key=None):#, temperature=TEMPERATURE):
    """Call LLM via LiteLLM, with transient-error backoff-retry.

    `api_key` is the caller's checked-out key when calls are being run
    concurrently off a key pool (see exam_eval/keys.py); left None, the key is
    resolved from the environment exactly as before.
    """
    if not HAS_LITELLM:
        raise RuntimeError("litellm is not installed")

    if model.startswith("vertex_ai/") and not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        # Fail fast instead of burning the retry budget: Vertex authenticates
        # via a service-account file, which `api_key` (a placeholder
        # concurrency token here -- see exam_eval/keys.py) cannot substitute
        # for. Mirrors exam_eval/llm.py's own preflight check.
        return None, {"error": "GOOGLE_APPLICATION_CREDENTIALS is not set. Vertex AI authenticates "
                                "via a service-account JSON file, not an API key -- set that env "
                                "var to its path."}

    call_kwargs = dict(
        model=model,
        messages=messages,
        # temperature=temperature,
        max_tokens=_MODEL_MAX_TOKENS_OVERRIDE.get(model, MAX_TOKENS),
        # No timeout was set here before -- litellm's own default (600s)
        # applied, so a stalled call silently ate 10 minutes before ever
        # reporting an error. 180s is generous for a single completion
        # (even a long reasoning trace at Groq's throughput) while
        # failing fast enough to actually debug a bad run instead of
        # waiting it out.
        timeout=180,
    )
    api_key = api_key or _resolve_api_key(model)
    if api_key:
        call_kwargs["api_key"] = api_key
    if model.startswith("vertex_ai/"):
        # api_key above (if any) is a placeholder concurrency token -- see
        # exam_eval/keys.py; litellm's vertex_ai route ignores it and
        # authenticates via GOOGLE_APPLICATION_CREDENTIALS instead.
        call_kwargs["vertex_project"] = ee_config.VERTEX_PROJECT
        call_kwargs["vertex_location"] = ee_config.VERTEX_LOCATION

    provider = capacity.provider_of(model)
    attempt = 0
    last_error = ""
    while attempt <= TRANSIENT_RETRY_BUDGET:
        attempt += 1
        try:
            # Under the provider's capacity gate: a momentarily-full shared
            # endpoint (NVIDIA NIM's "Worker local total request limit
            # reached (16/16)") is waited out with exponential backoff, with
            # every other worker's NEW call held back meanwhile, rather than
            # falling through to the generic `except Exception` below and
            # burning the cell as LLM_ERROR. See exam_eval/capacity.py.
            response = capacity.call_with_gate(
                provider, lambda: completion(**call_kwargs)
            )

            if not response.choices:
                # A reasoning model can legitimately spend its whole
                # max_tokens budget on hidden reasoning before ever emitting
                # visible content (observed directly wiring in Gemini 3.8
                # Flash's Vertex route) -- litellm then reports zero choices
                # rather than one choice with empty content, and
                # response.choices[0] below would raise a bare unhelpful
                # IndexError. Not transient, so fail with a clear message.
                raise RuntimeError(
                    "empty choices in response (likely max_tokens exhausted on hidden "
                    "reasoning before any visible output; usage=" +
                    repr(response.get("usage", {}) or {}) + ")"
                )

            def extract_text(message):
                fields = ["content", "reasoning_content", "reasoning", "thinking"]
                for f in fields:
                    val = message.get(f)
                    if val:
                        return val
                return ""

            text = extract_text(response.choices[0].message)
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }
            return text, usage

        except (litellm.RateLimitError, litellm.APIConnectionError, litellm.Timeout) as e:
            last_error = f"{type(e).__name__}: {e}"
            if attempt > TRANSIENT_RETRY_BUDGET:
                break
            wait_s = _rate_limit_wait_s(str(e), attempt) if isinstance(e, litellm.RateLimitError) \
                else TRANSIENT_BACKOFF_BASE ** attempt
            print(f"\n    [retry {attempt}/{TRANSIENT_RETRY_BUDGET}] {type(e).__name__}, "
                  f"waiting {wait_s:.1f}s ...", end="", flush=True)
            time.sleep(wait_s)
        except litellm.AuthenticationError as e:
            last_error = f"AuthenticationError: {e}"
            break  # not transient -- don't burn the retry budget
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            break

    return None, {"error": last_error}


# ===================================================================
# ANSWER CHECKING
# ===================================================================

# The multi-answer selection type has never actually been called
# `select_answer_multiple` in any registry. mathtypes_v0.2.0/registry.json
# (JEE Advanced) names it `select_multiple_answers` -- the same three words in
# a different order -- so this lookup matched nothing and every MCQ-Multiple
# question scored `no_answer` regardless of what the model answered. Measured
# on mt-audited-jee-22T75Th at the time this was found: 51 of 51 MCQ-Multiple
# cells, i.e. 100%, across all seven models.
#
# Both spellings are accepted rather than just correcting the constant, so
# results written under either name keep grading, and a registry that adds its
# own spelling later fails visibly (as no_answer) rather than being silently
# renamed here.
_SELECT_MULTIPLE_TYPES = ("select_multiple_answers", "select_answer_multiple")


def _labels_from_results_dict(step):
    """Recover the selected labels from a select-multiple step's `results` dict.

    `select_multiple_answers(results: "{'A': 'True', 'B': 'False', ...}")` is
    the registry's actual signature -- `results` is the only declared input,
    and `claimed_result` is a language keyword the compiler strips, so a model
    that follows the registry rather than the prompt template writes no
    claimed_result at all. The selection is still fully determined by the dict.
    """
    raw = step.get("inputs") or step.get("args") or {}
    results = raw.get("results") if isinstance(raw, dict) else None
    if isinstance(results, str):
        try:
            results = ast.literal_eval(results)
        except (ValueError, SyntaxError):
            return None
    if not isinstance(results, dict):
        return None
    picked = [str(k).strip() for k, v in results.items()
              if str(v).strip().lower() in ("true", "yes", "1")]
    return str(sorted(picked)) if picked else None


def _extract_select_answer_multiple_result(steps):
    """The model's claimed label set for an MCQ-Multiple question.

    Three sources, in descending order of directness. The first was the only
    one here, and it sent 38 of 240 stored CSIR cells to `no_answer` -- graded
    as unattempted although the answer was on the page:

      1. a select-multiple step's claimed_result  (103 of those cells)
      2. that step's `results` dict, when it carries no claimed_result -- the
         registry signature declares no such input, so a model working from
         the registry legitimately omits it                        (3 cells)
      3. a plain `select_answer` step, when the model closed a multi-correct
         question with the single-answer terminal. Its claim is still a real
         claim about which option(s) it picked, and several CSIR Part C keys
         name exactly one option anyway                           (17 cells)

    The remaining 18 had no terminal step at all -- a compile error or an
    exhausted correction budget -- and stay `no_answer`, which is correct:
    there is no claim to grade.
    """
    for step in reversed(steps):
        if step.get("type") in _SELECT_MULTIPLE_TYPES:
            claimed = step.get("claimed_result")
            if claimed:
                return claimed
            recovered = _labels_from_results_dict(step)
            if recovered:
                return recovered
    for step in reversed(steps):
        if step.get("type") == "select_answer" and step.get("claimed_result"):
            return step.get("claimed_result")
    return None


def _extract_numeric_result(steps):
    """Find the last numeric-producing step result (evaluate_expression, solve_linear, etc.)."""
    numeric_types = {
        "evaluate_expression", "solve_linear", "solve_polynomial",
        "evaluate_integral_equation",
    }
    for step in reversed(steps):
        if step.get("type") in numeric_types and step.get("status") == "PASS":
            return step.get("claimed_result", "")
    return None


# Single-answer MCQ terminals. `match_multiple_choice` is `select_answer` as the
# empty-seed ablation rediscovered it (same dict_match verify, same arguments),
# so a registry carrying either one is graded the same way.
SELECT_ANSWER_TYPES = ("select_answer", "match_multiple_choice")


def check_final_answer(report, problem):
    """Check if the model's final answer matches the correct answer.

    Routes by question type:
    - MCQ-Single / Matching: last select_answer step
    - MCQ-Multiple: last select_answer_multiple step; parse list, sort, concat
    - Numerical: last numeric step; delegate to jee_data.check_answer
    """
    qt = problem.get("question_type", "MCQ-Single")

    if report is None:
        return False, "No verification report"

    steps = report.get("step_results", [])
    if not steps:
        return False, "No steps in report"

    if qt in ("MCQ-Single", "Matching"):
        for step in reversed(steps):
            if step.get("type") in SELECT_ANSWER_TYPES:
                if step.get("status") == "PASS":
                    return True, "Correct answer selected"
                else:
                    return False, f"select_answer failed: {step.get('detail', '')}"
        return False, "No select_answer step found"

    if qt == "MCQ-Multiple":
        raw = _extract_select_answer_multiple_result(steps)
        if raw is None:
            return False, "No select_answer_multiple step found"
        try:
            labels = ast.literal_eval(raw)
            extracted = "".join(sorted(str(l).strip().upper() for l in labels))
        except (ValueError, SyntaxError):
            extracted = raw.strip().upper()
        correct = problem.get("answer", "").strip().upper()
        ok = extracted == correct
        return ok, f"extracted={extracted!r} correct={correct!r}"

    if qt == "Numerical":
        raw = _extract_numeric_result(steps)
        if raw is None:
            return False, "No numeric result step found"
        ok = check_answer(raw, problem)
        return ok, f"extracted={raw!r}"

    return False, f"Unknown question type: {qt}"


# ===================================================================
# SINGLE PROBLEM EVALUATION
# ===================================================================

def _apply_answer_check(pass_result, report, answer_check):
    """Downgrade a clean pass that carries no gradeable answer to NO_ANSWER.

    `_build_pass_result` calls a pass CORRECT when nothing FAILed or ERRORed --
    which a program with zero steps, or with no answer-bearing final step,
    satisfies vacuously, so the loop stopped and the cell was a certain loss
    it never tried to repair (51 of Gemma 4 31B's 705 audited cells, 50 of
    them at pass 1). `answer_check(report)` returns a diagnostic when the
    grader would find no answer, else None; the diagnostic is prepended to the
    compiler output the correction prompt shows the model."""
    if answer_check is None or pass_result.get("verdict") != "CORRECT":
        return
    msg = answer_check(report)
    if msg:
        pass_result["verdict"] = "NO_ANSWER"
        pass_result["compiler_output"] = msg + "\n\n" + (pass_result.get("compiler_output") or "")


def evaluate_problem(model, problem, registry, system_prompt,
                     max_corrections=3, output_dir=None, skip_images=False,
                     api_key=None, prompt_variant="default", answer_check=None):
    """Run full MathTypes evaluation pipeline on a single problem.

    Every call this problem makes -- pass 1 and each correction pass -- uses
    the same `api_key`, so a pooled key stays checked out for one problem's
    whole conversation rather than being shared mid-derivation.

    `answer_check` (opt-in; None keeps the published behaviour): see
    _apply_answer_check.
    """
    slug = make_qid_slug(problem)

    result = {
        "problem_id": slug,
        "model": model,
        "timestamp": datetime.now().isoformat(),
        "question_type": problem.get("question_type", "MCQ-Single"),
        "correct_answer": problem.get("answer", ""),
        "passes": [],
        "final_verdict": None,
        "single_pass_verdict": None,
        "answer_correct": None,
        "total_tokens": 0,
        "num_passes": 0,
        "feedback_mode": FEEDBACK_MODE,
    }

    if output_dir:
        prob_dir = Path(output_dir) / slug
        prob_dir.mkdir(parents=True, exist_ok=True)
    else:
        prob_dir = None

    user_content = build_user_message(problem, skip_images=skip_images, registry=registry)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    print(f"  {slug}: ", end="", flush=True)

    # ─── Pass 1 ───
    response_text, usage = call_llm(model, messages, api_key=api_key)

    if response_text is None:
        print(f"LLM_ERROR ({usage.get('error')})")
        result["passes"].append({"pass_number": 1, "error": usage.get("error")})
        result["final_verdict"] = "LLM_ERROR"
        result["single_pass_verdict"] = "LLM_ERROR"
        result["num_passes"] = 1
        if DEBUG_MODE:
            _debug_write(f"\n{'='*60}")
            _debug_write(f"LLM_ERROR | {slug} | Pass 1")
            _debug_write(f"Error: {usage.get('error')}")
            time.sleep(TIME_VALUE)
        return result

    result["total_tokens"] += usage.get("total_tokens", 0)

    mt_code = extract_mt_code(response_text, registry)
    ir, report, compiler_output = compile_mt(mt_code, registry)

    pass_result = _build_pass_result(1, mt_code, compiler_output, usage, report)
    _apply_answer_check(pass_result, report, answer_check)
    compiler_output = pass_result["compiler_output"]
    result["passes"].append(pass_result)

    if prob_dir:
        (prob_dir / "pass1.mt").write_text(mt_code, encoding="utf-8")
        (prob_dir / "pass1_raw.txt").write_text(response_text, encoding="utf-8")
        (prob_dir / "pass1_result.json").write_text(json.dumps(pass_result, indent=2), encoding="utf-8")

    print(f"P1:{pass_result['verdict']}", end="", flush=True)

    if DEBUG_MODE:
        _debug_write(f"\n{'='*60}")
        _debug_write(f"PASS 1 | {slug} | Verdict: {pass_result['verdict']}")
        _debug_write(f"--- MT CODE ---\n{mt_code}")
        _debug_write(f"--- COMPILER OUTPUT ---\n{compiler_output}")
        _debug_write(f"--- RAW RESPONSE ---\n{response_text}")
        time.sleep(TIME_VALUE)

    # ─── Correction loop ───
    current_verdict = pass_result["verdict"]
    current_mt = mt_code
    current_output = compiler_output
    messages.append({"role": "assistant", "content": response_text})

    for cnum in range(2, max_corrections + 2):
        if current_verdict == "CORRECT":
            break

        if FEEDBACK_MODE == "generic" and current_verdict == "INCORRECT":
            feedback = "generic"
            correction_prompt = GENERIC_CORRECTION.format(mt_code=current_mt)
        else:
            feedback = "diagnostic"
            # Variant-scoped: `default` resolves to generate_correction_prompt
            # unchanged, so cells made under it stay comparable with every run
            # that predates variants. See prompt_variants.GROUNDED_CORRECTION.
            correction_prompt = prompt_variants.build_correction_prompt(
                current_mt, current_output, prompt_variant)
        # Per correction pass, which message it was sent, so the C2 analysis
        # can separate the passes the control actually changed from the
        # compile-error passes it deliberately left alone.
        result.setdefault("correction_feedback", []).append(
            {"pass": cnum, "after_verdict": current_verdict, "feedback": feedback})
        messages.append({"role": "user", "content": correction_prompt})

        response_text, usage = call_llm(model, messages, api_key=api_key)
        if response_text is None:
            print(f" P{cnum}:LLM_ERROR ({usage.get('error')})", end="", flush=True)
            result["passes"].append({"pass_number": cnum, "verdict": "LLM_ERROR", "error": usage.get("error")})
            if DEBUG_MODE:
                _debug_write(f"\n{'='*60}")
                _debug_write(f"LLM_ERROR | {slug} | Pass {cnum}")
                _debug_write(f"Error: {usage.get('error')}")
                time.sleep(TIME_VALUE)
            break

        result["total_tokens"] += usage.get("total_tokens", 0)

        mt_code = extract_mt_code(response_text, registry)
        ir, report, compiler_output = compile_mt(mt_code, registry)

        pass_result = _build_pass_result(cnum, mt_code, compiler_output, usage, report)
        _apply_answer_check(pass_result, report, answer_check)
        compiler_output = pass_result["compiler_output"]
        result["passes"].append(pass_result)

        if prob_dir:
            (prob_dir / f"pass{cnum}.mt").write_text(mt_code, encoding="utf-8")
            (prob_dir / f"pass{cnum}_raw.txt").write_text(response_text, encoding="utf-8")
            (prob_dir / f"pass{cnum}_result.json").write_text(
                json.dumps(pass_result, indent=2), encoding="utf-8")

        print(f" P{cnum}:{pass_result['verdict']}", end="", flush=True)

        current_verdict = pass_result["verdict"]
        current_mt = mt_code
        current_output = compiler_output
        messages.append({"role": "assistant", "content": response_text})

        if DEBUG_MODE:
            _debug_write(f"\n{'='*60}")
            _debug_write(f"PASS {cnum} | {slug} | Verdict: {pass_result['verdict']}")
            _debug_write(f"--- MT CODE ---\n{mt_code}")
            _debug_write(f"--- COMPILER OUTPUT ---\n{compiler_output}")
            _debug_write(f"--- RAW RESPONSE ---\n{response_text}")
            time.sleep(TIME_VALUE)

    # ─── Final result ───
    result["final_verdict"] = result["passes"][-1].get("verdict", "UNKNOWN")
    result["single_pass_verdict"] = result["passes"][0].get("verdict", "UNKNOWN")
    result["num_passes"] = len(result["passes"])

    last_report = None
    for p in reversed(result["passes"]):
        if "report_data" in p:
            last_report = p["report_data"]
            break

    if last_report:
        answer_ok, answer_detail = check_final_answer(last_report, problem)
        result["answer_correct"] = answer_ok
        result["answer_detail"] = answer_detail

    print(f" -> {result['final_verdict']}")

    if prob_dir:
        (prob_dir / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        
    if DEBUG_MODE:
        _debug_write(f"\n{'='*60}")
        _debug_write(f"FINAL | {slug} | {result['final_verdict']} | correct={result.get('answer_correct')}")
        time.sleep(TIME_VALUE)

    return result


def _build_pass_result(pass_number, mt_code, compiler_output, usage, report):
    """Build a pass result dict from compilation output."""
    pass_result = {
        "pass_number": pass_number,
        "mt_code": mt_code,
        "compiler_output": compiler_output,
        "usage": usage,
    }

    if report:
        derivation = report.get("derivation") or {}
        if report["failed"] or report["errors"]:
            verdict = "INCORRECT"
        elif derivation.get("vacuous") and GROUNDING_GATE:
            # Every step the model wrote checks out, but it wrote almost none:
            # a distinct verdict rather than INCORRECT, so the correction loop
            # fires while the ablations can still tell "got the math wrong"
            # apart from "never submitted the math for checking".
            verdict = "UNGROUNDED"
        elif derivation.get("over_comment_budget") and COMMENT_BUDGET_ENFORCED:
            verdict = "OVER_COMMENT_BUDGET"
        else:
            verdict = "CORRECT"
        pass_result["verdict"] = verdict
        pass_result["passed"] = report["passed"]
        pass_result["failed"] = report["failed"]
        pass_result["unverified"] = report["unverified"]
        pass_result["coverage"] = report["coverage"]
        pass_result["first_failure"] = report["first_failure"]
        pass_result["derivation"] = derivation
        pass_result["report_data"] = report
    else:
        pass_result["verdict"] = "COMPILE_ERROR"

    return pass_result


# ===================================================================
# MULTI-RUN AGGREGATION
# ===================================================================

def aggregate_single_run(results):
    """Compute stats for a single run."""
    total = len(results)
    skipped = sum(1 for r in results if r.get("final_verdict") == "SKIPPED")
    evaluated = total - skipped

    if evaluated == 0:
        return {"total": total, "skipped": skipped, "evaluated": 0}

    sp_correct = sum(1 for r in results if r.get("single_pass_verdict") == "CORRECT")
    final_correct = sum(1 for r in results if r.get("final_verdict") == "CORRECT")
    compile_errors = sum(1 for r in results if r.get("single_pass_verdict") == "COMPILE_ERROR")
    corrected = sum(1 for r in results
                    if r.get("single_pass_verdict") != "CORRECT"
                    and r.get("final_verdict") == "CORRECT")
    total_tokens = sum(r.get("total_tokens", 0) for r in results)

    coverages = []
    for r in results:
        if r.get("passes") and "coverage" in r["passes"][0]:
            coverages.append(r["passes"][0]["coverage"])

    # Guardrails for `avg_coverage`, which is a ratio and therefore reads 1.0
    # for a derivation that collapsed to a single trivial step. These say how
    # much derivation the coverage figure is actually describing; a run whose
    # coverage rose while collapse_rate rose with it has not improved.
    finals = [r["passes"][-1].get("derivation") or {}
              for r in results if r.get("passes")]
    finals = [d for d in finals if d]
    n_der = len(finals)
    mean_of = lambda key: (sum(d.get(key, 0) for d in finals) / n_der) if n_der else 0

    return {
        "total": total,
        "skipped": skipped,
        "evaluated": evaluated,
        "single_pass_correct": sp_correct,
        "final_correct": final_correct,
        # --- Assay confidence -------------------------------------------
        # These count cells whose derivation the TYPE SYSTEM accepted: for
        # MCQ-Single/Matching, a select_answer step that PASSed against the
        # model's own `choices` dict; for the other question types, a final
        # claim consistent with its own derivation. The official answer key is
        # not consulted (that is `graded_accuracy`, computed separately in
        # hardset_mathtypes_runner.grade_against_truth).
        #
        # They were called `single_pass_accuracy` / `final_accuracy`, which
        # read as correctness and are not: on the stored CSIR runs the final
        # figure is 70-100% while graded accuracy is 0-20%. That gap is the
        # measurement -- how confident MathTypes made the model that it was
        # right, against how often it was -- so the metric is kept exactly as
        # it was and only renamed. `assay_*_confidence` vs `graded_accuracy`
        # is the contrast to report.
        #
        # The old keys are still written, as aliases, because the whole stored
        # results tree and analysis.py/_stats.py/plot_*.py read them. New work
        # should read the `assay_*` names.
        "assay_sp_confidence": sp_correct / evaluated,
        "assay_final_confidence": final_correct / evaluated,
        "single_pass_accuracy": sp_correct / evaluated,   # deprecated alias
        "final_accuracy": final_correct / evaluated,      # deprecated alias
        "compile_errors": compile_errors,
        "ungrounded": sum(1 for r in results if r.get("final_verdict") == "UNGROUNDED"),
        "corrected_after_feedback": corrected,
        "avg_coverage": sum(coverages) / len(coverages) if coverages else 0,
        "collapse_rate": sum(1 for d in finals if d.get("vacuous")) / n_der if n_der else 0,
        "unsourced_final_rate": sum(1 for d in finals if d.get("unsourced_final")) / n_der if n_der else 0,
        "over_budget_rate": sum(1 for d in finals if d.get("over_comment_budget")) / n_der if n_der else 0,
        "avg_steps": mean_of("n_steps"),
        "avg_comment_lines": mean_of("comment_lines"),
        "avg_comment_share": mean_of("comment_share"),
        "total_tokens": total_tokens,
    }


def aggregate_multi_run(all_run_stats):
    """Compute mean, std, 95% CI across multiple runs."""
    if not all_run_stats:
        return {}

    n = len(all_run_stats)
    metrics = ["assay_sp_confidence", "assay_final_confidence",
               "single_pass_accuracy", "final_accuracy",   # deprecated aliases
               "avg_coverage",
               "collapse_rate", "unsourced_final_rate", "over_budget_rate",
               "avg_steps", "avg_comment_lines", "avg_comment_share",
               "compile_errors", "ungrounded", "corrected_after_feedback"]

    agg = {"num_runs": n}

    for metric in metrics:
        values = [s.get(metric, 0) for s in all_run_stats]
        mean = sum(values) / n
        if n > 1:
            variance = sum((v - mean) ** 2 for v in values) / (n - 1)
            std = math.sqrt(variance)
            ci_95 = 1.96 * std / math.sqrt(n)
        else:
            std = 0
            ci_95 = 0

        agg[metric] = {
            "mean": round(mean, 4),
            "std": round(std, 4),
            "ci_95": round(ci_95, 4),
            "min": round(min(values), 4),
            "max": round(max(values), 4),
            "values": [round(v, 4) for v in values],
        }

    agg["total_tokens"] = sum(s.get("total_tokens", 0) for s in all_run_stats)
    return agg


def print_multi_run_summary(agg, model):
    """Print formatted multi-run summary."""
    n = agg.get("num_runs", 0)
    print(f"\n{'='*65}")
    print(f"  MULTI-RUN SUMMARY: {model} ({n} runs)")
    print(f"{'='*65}")

    for metric in ["assay_sp_confidence", "assay_final_confidence", "avg_coverage",
                   "collapse_rate", "unsourced_final_rate", "over_budget_rate",
                   "avg_comment_share"]:
        if metric in agg:
            d = agg[metric]
            print(f"  {metric:30s}: {d['mean']*100:5.1f}% "
                  f"± {d['ci_95']*100:.1f}% (std={d['std']*100:.1f}%)")

    for metric in ["avg_steps", "avg_comment_lines", "compile_errors", "ungrounded",
                   "corrected_after_feedback"]:
        if metric in agg:
            d = agg[metric]
            print(f"  {metric:30s}: {d['mean']:5.1f} ± {d['ci_95']:.1f}")

    cov = agg.get("avg_coverage", {}).get("mean")
    col = agg.get("collapse_rate", {}).get("mean")
    if cov is not None and col:
        print(f"\n  NOTE: avg_coverage is a ratio over steps written, so it cannot")
        print(f"  distinguish a fully-verified derivation from one that verified")
        print(f"  almost nothing. {col*100:.1f}% of derivations here collapsed; read")
        print(f"  the {cov*100:.1f}% coverage against that number, not on its own.")

    print(f"  {'total_tokens':30s}: {agg.get('total_tokens', 0)}")
    print(f"{'='*65}\n")


# ===================================================================
# Resume helpers
# ===================================================================

def compute_resume_state(model_base_dir: Path, problems: list, num_runs: int, model: str):
    """
    Inspect on-disk run state by scanning per-question folders (not run_summary.json,
    which can be stale after crashes) and decide where to resume.

    For every existing `run_<N>` directory in [1, num_runs]:
      - per-question subdirs with `result.json` are considered complete
      - subdirs without `result.json` are auto-deleted (partial, will be redone)
      - run_summary.json is rebuilt from the actually-present `result.json` files

    Returns one of:
      ("complete",            ordered_stats)
      ("needs_aggregate_only", ordered_stats)
      ("needs_runs",           results_by_run, backfill, next_fresh_run)

    results_by_run: dict[int, list[dict]] of loaded result.json contents per run.
    backfill: list of (run_num, [dataset_indices_to_redo]) in ascending run order;
              dataset indices are also sorted ascending within each entry.
    next_fresh_run: first run_num for the forward loop (None if no fresh runs needed).
    """
    slug_to_idx = {make_qid_slug(p): i for i, p in enumerate(problems)}
    all_slugs = set(slug_to_idx)

    max_existing_run = 0
    for run_num in range(1, num_runs + 1):
        if (model_base_dir / f"run_{run_num}").exists():
            max_existing_run = run_num

    if max_existing_run == 0:
        return ("needs_runs", {}, [], 1)

    results_by_run: dict = {}
    complete_slugs_by_run: dict = {}

    for run_num in range(1, max_existing_run + 1):
        run_dir = model_base_dir / f"run_{run_num}"
        if not run_dir.exists():
            run_dir.mkdir(parents=True, exist_ok=True)
            results_by_run[run_num] = []
            complete_slugs_by_run[run_num] = set()
            continue

        results = []
        complete = set()
        partials = []
        for prob_dir in run_dir.iterdir():
            if not prob_dir.is_dir() or prob_dir.name not in slug_to_idx:
                continue
            result_json = prob_dir / "result.json"
            if result_json.exists():
                with open(result_json, encoding="utf-8") as f:
                    results.append(json.load(f))
                complete.add(prob_dir.name)
            else:
                partials.append(prob_dir)

        # A question folder with no result.json is normally the debris of a
        # crashed run, safe to delete and redo. But it is INDISTINGUISHABLE
        # from a folder another process is writing right now: result.json is
        # only written after the last correction pass, so a live, healthy
        # question looks exactly like a dead one for minutes at a time.
        #
        # Deleting one out from under a running eval kills it -- the running
        # process then fails with FileNotFoundError on its next passN.mt write,
        # losing that question and every question after it in the batch. Two
        # invocations against the same --run-tag is all it takes, including a
        # read-only-looking one, since this scan runs on almost every entry
        # point.
        #
        # So: leave recently-touched folders alone. A genuinely dead partial is
        # still collected on the next invocation once it has gone cold.
        for p in partials:
            age = time.time() - max(
                (f.stat().st_mtime for f in p.rglob("*") if f.is_file()),
                default=p.stat().st_mtime,
            )
            if age < PARTIAL_FOLDER_GRACE_S:
                print(f"  [resume] KEEPING partial folder run_{run_num}/{p.name} "
                      f"(touched {age:.0f}s ago -- another run may be writing it; "
                      f"not deleting anything younger than {PARTIAL_FOLDER_GRACE_S}s)")
                continue
            print(f"  [resume] deleting partial folder (no result.json): "
                  f"run_{run_num}/{p.name}")
            shutil.rmtree(p)

        results.sort(key=lambda r: slug_to_idx.get(r.get("problem_id", ""), 0))
        results_by_run[run_num] = results
        complete_slugs_by_run[run_num] = complete

        stats = aggregate_single_run(results)
        with open(run_dir / "run_summary.json", "w", encoding="utf-8") as f:
            json.dump({
                "model": model,
                "run_number": run_num,
                "timestamp": datetime.now().isoformat(),
                "stats": stats,
                "results": results,
            }, f, indent=2, default=str)

    backfill = []
    for n in range(1, max_existing_run + 1):
        if complete_slugs_by_run[n] != all_slugs:
            missing = sorted(slug_to_idx[s] for s in all_slugs - complete_slugs_by_run[n])
            backfill.append((n, missing))

    next_fresh_run = max_existing_run + 1 if max_existing_run < num_runs else None

    if not backfill and next_fresh_run is None:
        ordered_stats = [aggregate_single_run(results_by_run[n])
                         for n in range(1, max_existing_run + 1)]
        if (model_base_dir / "aggregate.json").exists():
            return ("complete", ordered_stats)
        return ("needs_aggregate_only", ordered_stats)

    return ("needs_runs", results_by_run, backfill, next_fresh_run)


# ===================================================================
# CLI
# ===================================================================

def main():
    parser = argparse.ArgumentParser(
        description="MathTypes JEE Advanced Evaluation Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--model", action="append", required=True,
                        help="LiteLLM model ID (can specify multiple)")
    parser.add_argument("--mode", choices=["hard", "full"], required=True,
                        help="'hard' = JEE-hard subset from CSV, 'full' = all JEE Math questions")
    parser.add_argument("--math-hard", default=str(HARD_CSV_DEFAULT),
                        help="Path to jee_hard_questions_math.csv (required for --mode hard)")
    parser.add_argument("--combined-csv", default=str(COMBINED_CSV_DEFAULT),
                        help="Path to jee_advanced_combined_fixed.csv")
    parser.add_argument("--num-runs", type=int, default=1,
                        help="Number of evaluation runs (default: 1)")
    parser.add_argument("--max-corrections", type=int, default=3,
                        help="Max correction turns per problem (default: 3)")
    parser.add_argument("--no-vision", action="store_true",
                        help="Skip image for questions (text-only fallback)")
    parser.add_argument("--registry", default=REGISTRY_PATH)
    parser.add_argument("--output-dir", default=RESULTS_DIR)
    parser.add_argument("--dry-run", action="store_true",
                        help="Generate prompts but don't call LLMs")
    parser.add_argument("--delay", type=float, default=1.0,
                        help="Delay between API calls in seconds (default: 1.0)")
    parser.add_argument("--limit", type=int, default=0,
                        help="Limit to first N problems (0 = no limit)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from on-disk state: scan per-question folders, "
                             "rebuild run_summary.json, backfill any missing questions "
                             "in existing runs (older holes first), then continue forward. "
                             "Folders without result.json are auto-deleted and redone.")
    parser.add_argument("--debug-model", action="store_true",
                        help="Enable debug mode for model interactions")

    args = parser.parse_args()

    registry = json.load(open(args.registry, encoding="utf-8"))
    system_prompt = generate_system_prompt(registry)

    print(f"\n{'='*60}")
    print(f"  Loading problems...")
    print(f"{'='*60}")

    if args.mode == "hard":
        problems = load_hard_problems(
            hard_csv_path=args.math_hard,
            combined_csv_path=args.combined_csv,
        )
        print(f"  Mode: JEE-hard-math")
    else:
        problems = load_full_problems(combined_csv_path=args.combined_csv)
        print(f"  Mode: JEE-full-math")

    if args.limit > 0:
        problems = problems[:args.limit]

    from collections import Counter
    qt_counts = Counter(p.get("question_type") for p in problems)

    print(f"  Total problems: {len(problems)}")
    print(f"  Question types: {dict(qt_counts)}")
    print(f"  System prompt: ~{len(system_prompt)//4} tokens")
    print(f"  Models: {args.model}")
    print(f"  Runs: {args.num_runs}")
    print(f"  Max corrections: {args.max_corrections}")
    
    if args.debug_model:
        global DEBUG_MODE, DEBUG_LOG, DEBUG_LOG_HANDLER
        DEBUG_MODE = True
        (Path(__file__).resolve().parent / "logs").mkdir(parents=True, exist_ok=True)
        print(f"\n{'='*60}")
        print(f"  DEBUG MODE: Model interactions will be printed in detail.")
        print(f"{'='*60}\n")
        litellm._turn_on_debug()

    if args.dry_run:
        print(f"\n[DRY RUN] No LLM calls will be made.\n")
        if problems:
            p = problems[0]
            user_msg = build_user_message(p, skip_images=args.no_vision, registry=registry)
            slug = make_qid_slug(p)
            print(f"Sample user prompt for {slug}:")
            if isinstance(user_msg, list):
                for block in user_msg:
                    if block.get("type") == "text":
                        print(block["text"])
                    elif block.get("type") == "image_url":
                        print("[IMAGE: base64 encoded]")
            else:
                print(user_msg)
        return

    for model in args.model:
        model_slug = model.replace("/", "_")
        model_base_dir = Path(args.output_dir) / model_slug
        model_base_dir.mkdir(parents=True, exist_ok=True)

        if DEBUG_MODE:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_path = (Path(__file__).resolve().parent / "logs") / f"{model_slug}_{args.mode}_{ts}.log"
            DEBUG_LOG = open(log_path, "w", encoding="utf-8")
            DEBUG_LOG_HANDLER = logging.FileHandler(log_path, encoding="utf-8")
            DEBUG_LOG_HANDLER.setLevel(logging.DEBUG)
            DEBUG_LOG_HANDLER.setFormatter(logging.Formatter("%(name)s | %(levelname)s | %(message)s"))
            logging.getLogger("LiteLLM").addHandler(DEBUG_LOG_HANDLER)
            print(f"  [DEBUG] Logging to {log_path}")

        # --- Determine start point (resume logic or fresh start) ---
        run_stats_by_num: dict = {}
        results_by_run: dict = {}
        backfill: list = []
        next_fresh_run = 1

        if args.resume:
            state = compute_resume_state(model_base_dir, problems, args.num_runs, model)
            status = state[0]

            if status == "complete":
                print(f"\n  [{model_slug}] already complete — skipping.")
                continue

            if status == "needs_aggregate_only":
                ordered_stats = list(state[1])
                for i, s in enumerate(ordered_stats, start=1):
                    run_stats_by_num[i] = s
                next_fresh_run = None
                print(f"\n  [{model_slug}] all {args.num_runs} runs done — writing aggregate.json ...")
            else:
                # ("needs_runs", results_by_run, backfill, next_fresh_run)
                results_by_run = state[1]
                backfill = state[2]
                next_fresh_run = state[3]
                backfill_runs = {n for n, _ in backfill}
                for n in sorted(results_by_run):
                    if n not in backfill_runs:
                        run_stats_by_num[n] = aggregate_single_run(results_by_run[n])
                if backfill:
                    summary = ", ".join(f"run_{n}: {len(idxs)} missing"
                                        for n, idxs in backfill)
                    print(f"\n  [{model_slug}] backfilling {len(backfill)} incomplete "
                          f"run(s) before continuing — {summary}")
                if next_fresh_run is not None and next_fresh_run <= args.num_runs:
                    print(f"  [{model_slug}] forward loop will resume at "
                          f"run_{next_fresh_run}")

        # --- Phase A: backfill older holes ---
        for run_num, missing_idx_list in backfill:
            print(f"\n{'-'*60}")
            print(f"  BACKFILL RUN {run_num}/{args.num_runs} — "
                  f"{len(missing_idx_list)} missing problem(s) — {model}")
            print(f"{'-'*60}")

            run_dir = model_base_dir / f"run_{run_num}"
            run_dir.mkdir(parents=True, exist_ok=True)
            existing_results = results_by_run.get(run_num, [])
            new_results = []

            for idx in missing_idx_list:
                problem = problems[idx]
                try:
                    result = evaluate_problem(
                        model=model,
                        problem=problem,
                        registry=registry,
                        system_prompt=system_prompt,
                        max_corrections=args.max_corrections,
                        output_dir=str(run_dir),
                        skip_images=args.no_vision,
                    )
                    new_results.append(result)
                    time.sleep(args.delay)
                except Exception as e:
                    slug = make_qid_slug(problem)
                    print(f"  {slug}: ERROR — {e}")
                    traceback.print_exc()

            combined = existing_results + new_results
            run_stats = aggregate_single_run(combined)
            run_stats_by_num[run_num] = run_stats

            with open(run_dir / "run_summary.json", "w", encoding="utf-8") as f:
                json.dump({
                    "model": model,
                    "run_number": run_num,
                    "timestamp": datetime.now().isoformat(),
                    "stats": run_stats,
                    "results": combined,
                }, f, indent=2, default=str)

            print(f"\n  Run {run_num} (backfill) — "
                  f"assay-SP: {run_stats.get('assay_sp_confidence', 0)*100:.1f}% | "
                  f"assay-final: {run_stats.get('assay_final_confidence', 0)*100:.1f}%")

        # --- Phase B: forward loop for fresh runs ---
        forward_range = (range(next_fresh_run, args.num_runs + 1)
                         if next_fresh_run is not None else range(0))
        for run_num in forward_range:
            print(f"\n{'-'*60}")
            print(f"  RUN {run_num}/{args.num_runs} — {model}")
            print(f"{'-'*60}")

            run_dir = model_base_dir / f"run_{run_num}"
            run_dir.mkdir(parents=True, exist_ok=True)

            run_results = []

            for problem in problems:
                try:
                    result = evaluate_problem(
                        model=model,
                        problem=problem,
                        registry=registry,
                        system_prompt=system_prompt,
                        max_corrections=args.max_corrections,
                        output_dir=str(run_dir),
                        skip_images=args.no_vision,
                    )
                    run_results.append(result)
                    time.sleep(args.delay)

                except Exception as e:
                    slug = make_qid_slug(problem)
                    print(f"  {slug}: ERROR — {e}")
                    traceback.print_exc()

            run_stats = aggregate_single_run(run_results)
            run_stats_by_num[run_num] = run_stats

            run_summary_path = run_dir / "run_summary.json"
            with open(run_summary_path, "w", encoding="utf-8") as f:
                json.dump({
                    "model": model,
                    "run_number": run_num,
                    "timestamp": datetime.now().isoformat(),
                    "stats": run_stats,
                    "results": run_results,
                }, f, indent=2, default=str)

            print(f"\n  Run {run_num} — "
                  f"assay-SP: {run_stats.get('assay_sp_confidence', 0)*100:.1f}% | "
                  f"assay-final: {run_stats.get('assay_final_confidence', 0)*100:.1f}%")

        all_run_stats = [run_stats_by_num[n] for n in sorted(run_stats_by_num)]

        # --- Aggregate ---
        # Write aggregate.json when doing a multi-run eval, or when --resume
        # has collected all num_runs worth of stats (including from disk).
        write_aggregate = args.num_runs > 1 or (
            args.resume and len(all_run_stats) == args.num_runs
        )
        if write_aggregate:
            multi_agg = aggregate_multi_run(all_run_stats)
            print_multi_run_summary(multi_agg, model)

            agg_path = model_base_dir / "aggregate.json"
            with open(agg_path, "w", encoding="utf-8") as f:
                json.dump({
                    "model": model,
                    "mode": args.mode,
                    "num_runs": args.num_runs,
                    "max_corrections": args.max_corrections,
                    "timestamp": datetime.now().isoformat(),
                    "aggregate": multi_agg,
                    "per_run_stats": all_run_stats,
                }, f, indent=2, default=str)
            print(f"  Aggregate saved to: {agg_path}")
        elif all_run_stats:
            stats = all_run_stats[0]
            print(f"\n{'='*60}")
            print(f"  SUMMARY: {model}")
            print(f"{'='*60}")
            print(f"  Problems:       {stats.get('evaluated', 0)} "
                  f"(+{stats.get('skipped', 0)} skipped)")
            print(f"  Assay SP confidence:    {stats.get('assay_sp_confidence', 0)*100:.1f}%")
            print(f"  Assay final confidence: {stats.get('assay_final_confidence', 0)*100:.1f}%")
            print(f"  Compile errors: {stats.get('compile_errors', 0)}")
            print(f"  Corrected:      {stats.get('corrected_after_feedback', 0)}")
            print(f"  Avg coverage:   {stats.get('avg_coverage', 0)*100:.1f}%")
            print(f"  Total tokens:   {stats.get('total_tokens', 0)}")
            print(f"{'='*60}")

        if DEBUG_LOG_HANDLER is not None:
            logging.getLogger("LiteLLM").removeHandler(DEBUG_LOG_HANDLER)
            DEBUG_LOG_HANDLER.close()
            DEBUG_LOG_HANDLER = None
        if DEBUG_LOG is not None:
            DEBUG_LOG.close()
            DEBUG_LOG = None


if __name__ == "__main__":
    main()
