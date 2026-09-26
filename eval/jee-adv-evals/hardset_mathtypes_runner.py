"""
MathTypes Hard-Subset Evaluation Runner

Tests what the CURRENT MathTypes grammar can do on the Full-APE hard subset
(datasets/fullape_final_eval_set.csv), across both its provenances.

Since the per-exam registry split (pipeline/split_registries.py) there is no
single "the grammar": each exam family has its own diverged registry and is
evaluated against that one, resolved through pipeline/config.py's SESSIONS --
    jee_advanced            mathtypes_v0.2.0/registry.json          (22T / 75Th)
    oxford_tmua             registries/oxford_tmua.json
    brazil_ita, brazil_ime  registries/brazil_ita_ime.json  (pooled)
    cmi_entrance_msc_phd    registries/cmi.json
    csir_net                registries/csir_net.json
Use --registry only to force one registry across all exams, for ablations.

The two provenances:
  - jee_advanced : the original JEE Advanced hard rows this whole pipeline
                    (generate_prompt.py / jee_eval_runner.py / the
                    mathtypes-v0.1.0 compile/verify engine) was built for.
  - exam_eval     : the five newer exams (CMI, CSIR-NET, TMUA, IME, ITA),
                    each now carrying its own registry grown from its own
                    annotations rather than borrowing JEE's.

This is deliberately an EVAL, not an annotation run: the model solves each
problem from scratch using ONLY the existing registry vocabulary. It is
never shown the correct answer, and nothing it proposes is staged into the
registry -- there is no new_types/new_theorems merge path here at all,
unlike pilot/run_pilot.py's annotation pipeline. An unknown type/theorem id
the model invents simply fails compilation (SEMANTIC ERRORS), same as any
other mistake, and burns a correction attempt like any other failure.

Per explicit instruction, this REUSES eval/jee-adv-evals' own solve +
compile + verify + self-correction-loop machinery wholesale instead of
reimplementing it:
    build_user_message / extract_mt_code / compile_mt / call_llm /
    evaluate_problem / aggregate_single_run / aggregate_multi_run /
    compute_resume_state / print_multi_run_summary   (all from jee_eval_runner.py)
Two bugs in that machinery were fixed as a prerequisite (see
generate_prompt.py and jee_eval_runner.py's own comments for detail):
REGISTRY_PATH pointed at a directory that no longer exists after a rename,
and compile_mt's `from mathtypes.compiler import ...` couldn't resolve for
the same reason. Both are now fixed in place, so ordinary JEE-only runs of
jee_eval_runner.py also benefit (and now compile against the current
37T/48Th registry instead of erroring out).

Two independent "is this correct" signals per question, because they mean
different things:
  - MathTypes-internal (`answer_correct`/`final_verdict`, from
    evaluate_problem/check_final_answer, UNCHANGED): for MCQ-Single/Matching
    this is a derivation SELF-CONSISTENCY check (does the claimed result
    really match the claimed choice among the transcribed options), not a
    ground-truth comparison -- see check_final_answer's docstring in
    jee_eval_runner.py. For exam_eval-sourced Numerical/Expression rows
    specifically, this field is ALWAYS False: check_final_answer's
    Numerical path delegates to jee_data.check_answer(), which requires a
    JEE-specific `acceptable_values` list that exam_eval rows don't have.
    Left as-is rather than patched, to avoid touching jee_data.py's
    JEE-specific grading semantics for the sake of a field this script
    doesn't treat as authoritative anyway.
  - `graded_correct` (added HERE, this script's real headline metric):
    the model's extracted final claimed value, compared against the row's
    actual official `correct_answer` via exam_eval.scoring's comparators
    (SingleLetter/MultiLetter/Number/Expression) -- the same comparators
    exam_eval/run_hardset.py's plain-prompt baseline uses, so this number
    is directly comparable to that baseline's accuracy.

Problems are solved concurrently, one worker per API key, mirroring
mathtypes_v0.2.0/baselines/runner.py: a worker checks a key out of the
provider's pool (exam_eval/keys.py, numbered GEMINI_API_KEY_1/_2/... env
vars), keeps it for that problem's whole pass-1-plus-corrections
conversation, and returns it. With no numbered keys set the run is
sequential on the plain env var, exactly as it was before.

Usage (from eval/jee-adv-evals/):
    python hardset_mathtypes_runner.py --dry-run
    python hardset_mathtypes_runner.py --models gemma-4-31b --limit 5
    python hardset_mathtypes_runner.py                                    # all 3 OSS models, both sources
    python hardset_mathtypes_runner.py --sources exam_eval --num-runs 3
    python hardset_mathtypes_runner.py --exams jee --run-tag mt-audited-jee-22T75Th --num-runs 3
        # auto-resumes by default: if run_1 already exists for this run-tag
        # and this model, it's left alone and this does runs 2-3 only. A
        # partially-finished run_N is backfilled (only the missing
        # questions, not redone from scratch) before moving forward.
    python hardset_mathtypes_runner.py --restart                          # ignore existing runs, start over at run_1
    python hardset_mathtypes_runner.py --aggregate-only --run-tag mt-hardset-v1

Results land in their own tree, separate from both jee_eval_runner.py's
plain results/ and exam_eval/results_hardset/:
    eval/jee-adv-evals/results_hardset_mathtypes/<run_tag>/<model_slug>/run_<n>/<problem_slug>/result.json
"""

from __future__ import annotations

import csv
import io
import re
import json
import shutil
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent  # C:\full-ape

sys.path.insert(0, str(Path(__file__).resolve().parent))          # this dir: jee_eval_runner, jee_data, generate_prompt
sys.path.insert(0, str(REPO_ROOT / "mathtypes_v0.2.0"))            # for `from exam_eval import ...`

import jee_data
import jee_eval_runner as jer
import prompt_variants
from exam_eval import config as ee_config
from exam_eval import keys as ee_keys
from exam_eval import scoring as ee_scoring
from pipeline import config as pl_config

RESULTS_ROOT = Path(__file__).resolve().parent / "results_hardset_mathtypes"
MANIFEST = REPO_ROOT / "datasets" / "fullape_final_eval_set.csv"

# The three mid-size OSS models the hard subset was actually judged against
# (build_final_set.py's `judged_against`, exam_eval/results_hardset/hardset-v1/).
# NOT config.DEFAULT_MODEL_SLUGS, which also includes gemma-4-26b-a4b -- a
# fourth model registered in exam_eval/config.py but not part of this trio.
DEFAULT_MATHTYPES_MODEL_SLUGS = ["gemma-4-31b", "qwen-3-6-27b", "nemotron-3-nano-omni-30b-a3b-reasoning"]

# ===================================================================
# PER-EXAM RUN TAGS
# ===================================================================
# One tag per exam, and a run writes each exam's cells into ITS tag unless a
# tag is named explicitly.
#
# The failure this prevents: --run-tag applied to the whole invocation, so a
# run launched without --exams (or with the previous exam's tag still on the
# command line) filed one exam's cells under another exam's tag. Those cells
# were perfectly valid -- the registry is resolved per EXAM, not per tag, so a
# CSIR question in the JEE tag still compiled against the CSIR registry -- but
# nothing that reads results by tag could find them, and an aggregate.json for
# that tag silently mixed two exams. It happened four times in one evening
# (119 Muse CSIR cells, 39 Gemma, 9 GLM into the JEE tag; 34 TMUA cells into
# the CSIR tag).
#
# The tags below are the ones already on disk, so this changes where NEW cells
# go for CMI/IME/ITA only -- those three shared `mt-audited-cmi-ime-ita`, which
# is exactly the "one tag, several exams" shape that made misfiling invisible.
DEFAULT_RUN_TAG_FOR_EXAM = {
    "jee_advanced": "mt-audited-jee-22T75Th",
    "oxford_tmua": "mt-audited-tmua-26T56Th",
    "csir_net": "mt-audited-csir",
    "cmi_entrance_msc_phd": "mt-audited-cmi",
    "brazil_ime": "mt-audited-ime",
    "brazil_ita": "mt-audited-ita",
}

# Tokens that identify an exam inside a custom tag, so `--run-tag
# mt-audited-csir-v2` is accepted for csir_net and rejected for brazil_ita.
# Deliberately generous (any alias, and the exam id's own words) -- the check
# exists to catch the tag you forgot to change, not to police naming.
EXAM_TAG_TOKENS = {
    "jee_advanced": ("jee",),
    "oxford_tmua": ("tmua",),
    "csir_net": ("csir",),
    "cmi_entrance_msc_phd": ("cmi",),
    "brazil_ime": ("ime",),
    "brazil_ita": ("ita",),
}


def default_run_tag(exam: str) -> str:
    return DEFAULT_RUN_TAG_FOR_EXAM.get(exam, f"mt-{exam.replace('_', '-')}")


# ── Method fixes (opt-in) ────────────────────────────────────────────────
# Two corrections to the method found by auditing Gemma 4 31B's cells. Both
# are OFF by default so every published cell stays reproducible, and a run
# with either ON writes to its own tag (the production tag + FIX_TAG_SUFFIX),
# never into a production one.
#
#   no_answer_header  drop the `@correct_answer` directive from the system
#                     prompt (generate_prompt.generate_system_prompt).
#   require_answer    a clean pass with no gradeable answer is NO_ANSWER, not
#                     CORRECT, so the correction loop repairs it
#                     (jee_eval_runner._apply_answer_check).
#
#   generic_feedback  NOT a fix but a control arm (paper/llm-reviews/TRIAGE.md
#                     C2): correction passes after a verifier rejection are
#                     told only that the program has an error, not the
#                     verifier's diagnostic (jee_eval_runner.FEEDBACK_MODE).
#                     Stacks on top of the two fixes, so each model's control
#                     runs under the same prompt as its Table 3 row.
FIXES = {"no_answer_header": False, "require_answer": False, "generic_feedback": False}
FIX_TAG_SUFFIX = {
    (True, True): "-noheader",            # the "MathTypes (dropped header)" row
    (True, False): "-noheader-only",
    (False, True): "-reqanswer-only",
}
GENERIC_FEEDBACK_SUFFIX = "-genfb"


def fix_suffix(fixes: "dict | None" = None) -> str:
    f = fixes or FIXES
    sfx = FIX_TAG_SUFFIX.get((bool(f["no_answer_header"]), bool(f["require_answer"])), "")
    return sfx + (GENERIC_FEEDBACK_SUFFIX if f.get("generic_feedback") else "")


def fixed_run_tag(exam: str, fixes: "dict | None" = None) -> str:
    """Where a run with these fixes writes for this exam. compute_intervals
    reads the "MathTypes (dropped header)" row from here."""
    return default_run_tag(exam) + fix_suffix(fixes or {"no_answer_header": True,
                                                        "require_answer": True})


def run_signature(variant: str) -> str:
    """variant_signature plus the fixes, so the resume guard refuses to mix
    fixed and unfixed cells in one tree exactly as it refuses two variants."""
    sfx = fix_suffix()
    return prompt_variants.variant_signature(variant) + (f"+fix{sfx}" if sfx else "")


def no_answer_message(report, question_type: str) -> "str | None":
    """The require_answer check: a diagnostic when the grader would find no
    answer in this report, else None. Uses the grader's own extractor, so the
    loop and the grade can never disagree about what counts as an answer."""
    claimed = extract_claimed_answer_text(report, question_type) if report else None
    if claimed not in (None, ""):
        return None
    n_steps = len((report or {}).get("step_results") or [])
    if question_type in ("MCQ-Single", "Matching"):
        terminal = "a `select_answer` step naming your chosen option"
    elif question_type == "MCQ-Multiple":
        terminal = "a `select_multiple_answers` step listing every option you choose"
    else:
        terminal = ("a verified step whose `claimed_result` is the final value "
                    "(for example `evaluate_expression`)")
    head = ("NO ANSWER: your program contains no MathTypes steps at all -- only "
            "<thought> text and comments. Nothing was checked and there is nothing to grade."
            if n_steps == 0 else
            "NO ANSWER: your program compiled, but no step states the final answer in a "
            "form that can be graded.")
    return f"{head}\nWrite the derivation as typed steps and end with {terminal}."


def tag_names_exam(tag: str, exam: str) -> bool:
    """Does this tag mention this exam?

    Word-boundary matching, because `ime` is a substring of plenty of things
    and `mt-audited-jee` must not be read as naming brazil_ime.
    """
    parts = set(re.split(r"[^A-Za-z0-9]+", (tag or "").lower()))
    return any(tok in parts for tok in EXAM_TAG_TOKENS.get(exam, (exam,)))


def resolve_run_tags(explicit_tag, exams_present, force: bool = False):
    """exam -> tag for this invocation, with the custom tag checked.

    No --run-tag: every exam goes to its own default, so one invocation can
    cover several exams and still keep their trees apart.

    With --run-tag: the tag is used for every exam in scope, but only after
    confirming it names them. A custom tag covering several exams is refused
    outright -- that is the shape the per-exam split exists to remove, and it
    is how the misfiling went unnoticed. `--force-tag` overrides both checks
    for the cases the rule cannot know about (an ablation, a re-analysis tag).
    """
    sfx = fix_suffix()
    if sfx and explicit_tag and explicit_tag in DEFAULT_RUN_TAG_FOR_EXAM.values():
        raise SystemExit(
            f"--run-tag {explicit_tag!r} is a production tag, but method fixes are on "
            f"({sfx}). Fixed and unfixed cells must never share a tree. Drop --run-tag "
            f"to write to {default_run_tag(exams_present[0]) + sfx!r} and its siblings.")
    if not explicit_tag:
        return {e: default_run_tag(e) + sfx for e in exams_present}

    if len(exams_present) > 1 and not force:
        raise SystemExit(
            f"--run-tag {explicit_tag!r} was given for {len(exams_present)} exams "
            f"({', '.join(exams_present)}).\n"
            "  A named tag pins ONE exam: sharing a tag across exams is what let "
            "cells be filed under the wrong exam unnoticed.\n"
            "  Either drop --run-tag (each exam then writes to its own tag), run "
            "the exams one at a time, or pass --force-tag if you mean it.")

    bad = [e for e in exams_present if not tag_names_exam(explicit_tag, e)]
    if bad and not force:
        raise SystemExit(
            f"--run-tag {explicit_tag!r} does not name "
            f"{'these exams' if len(bad) > 1 else 'this exam'}: {', '.join(bad)}.\n"
            f"  Expected the tag to contain one of "
            f"{', '.join(EXAM_TAG_TOKENS.get(bad[0], (bad[0],)))}. "
            f"The default for {bad[0]} is {default_run_tag(bad[0])!r}.\n"
            "  Pass --force-tag to write there anyway.")
    return {e: explicit_tag for e in exams_present}

# exam_eval's answer_format <-> this pipeline's question_type. Bidirectional
# by construction (used to phrase the prompt AND, in reverse, to grade
# jee_advanced rows through the same exam_eval.scoring comparators).
FORMAT_TO_QTYPE = {
    "SingleLetter": "MCQ-Single",
    "MultiLetter": "MCQ-Multiple",
    "Number": "Numerical",
    "Expression": "Expression",
}
QTYPE_TO_FORMAT = {
    "MCQ-Single": "SingleLetter",
    "Matching": "SingleLetter",
    "MCQ-Multiple": "MultiLetter",
    "Numerical": "Number",
    "Expression": "Expression",
}


# ===================================================================
# PER-EXAM REGISTRIES
# ===================================================================
# As of the per-exam split (pipeline/split_registries.py) each exam family has
# its own diverged registry, so an eval MUST compile each problem against its
# own exam's vocabulary -- JEE Advanced against registry.json, CSIR-NET against
# registries/csir_net.json, and so on. Compiling a CSIR problem against the JEE
# registry would fail every type id CSIR added after the split and pay for 75
# JEE theorems it can't use.
#
# The mapping is not duplicated here: pipeline/config.py's SESSIONS is the
# single source of truth (its `books` are exactly the manifest's `exam` ids,
# with ITA and IME deliberately pooling one registry).


def registry_path_for_exam(exam: str) -> Path:
    session = pl_config.BOOK_TO_SESSION.get(exam)
    if session is None:
        raise SystemExit(
            f"no registry session for exam '{exam}'.\n"
            f"known exams: {', '.join(sorted(k for k, v in pl_config.BOOK_TO_SESSION.items() if v))}\n"
            "Add it to pipeline/config.py's SESSIONS if this exam is now in scope."
        )
    return pl_config.SESSION_REGISTRY_PATHS[session]


def load_registries(exams: "list[str]", override: "str | None" = None) -> "dict[str, tuple[dict, str]]":
    """exam id -> (registry dict, system prompt built from it).

    Registries are loaded once per distinct PATH, so ITA and IME (which pool
    brazil_ita_ime.json) share one parsed registry and one generated prompt
    rather than building the same prompt twice.
    """
    by_path: "dict[Path, tuple[dict, str]]" = {}
    out: "dict[str, tuple[dict, str]]" = {}
    for exam in exams:
        path = Path(override) if override else registry_path_for_exam(exam)
        if path not in by_path:
            if not path.exists():
                raise SystemExit(f"registry not found for exam '{exam}': {path}")
            reg = json.load(open(path, encoding="utf-8"))
            by_path[path] = (reg, jer.generate_system_prompt(
                reg, answer_header=not FIXES["no_answer_header"]))
        out[exam] = by_path[path]
    return out


# ===================================================================
# PROBLEM LOADING
# ===================================================================

def load_jee_advanced_problems(math_hard_csv=None, combined_csv=None) -> "list[dict]":
    problems = jee_data.load_hard_problems(
        hard_csv_path=math_hard_csv or jee_data.HARD_CSV_DEFAULT,
        combined_csv_path=combined_csv or jee_data.COMBINED_CSV_DEFAULT,
    )
    for p in problems:
        p["source"] = "jee_advanced"
        p["source_label"] = "JEE Advanced"
        p["uid"] = f"jee_advanced:{p.get('image_filename', '')}"
        p["exam"] = "jee_advanced"
    return problems


# Which loader each exam arrives through. jee_advanced has its own loader; every
# other exam in the final set is carried by the exam_eval manifest, which is why
# an exam filter has to be applied AFTER loading rather than by choosing sources.
SOURCE_FOR_EXAM = {"jee_advanced": "jee_advanced"}

# Short aliases, so `--exams tmua,jee` works as well as the canonical ids.
EXAM_ALIASES = {
    "tmua": "oxford_tmua",
    "jee": "jee_advanced",
    "jee_adv": "jee_advanced",
    "cmi": "cmi_entrance_msc_phd",
    "ime": "brazil_ime",
    "ita": "brazil_ita",
    "csir": "csir_net",
}


def known_exams() -> "dict[str, str]":
    """exam id -> source, read from the manifest so this never drifts from the
    data (a newly built final set adds its exams here for free)."""
    out = dict(SOURCE_FOR_EXAM)
    if MANIFEST.exists():
        for r in csv.DictReader(open(MANIFEST, encoding="utf-8")):
            exam, source = (r.get("exam") or "").strip(), (r.get("source") or "").strip()
            if exam and source:
                out.setdefault(exam, source)
    return out


def resolve_exams(raw: str) -> "list[str]":
    known = known_exams()
    SOURCE_FOR_EXAM.update(known)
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


def load_exam_eval_problems(min_failure_rate: "float | None" = None) -> "tuple[list[dict], Counter]":
    if not MANIFEST.exists():
        raise SystemExit(
            f"manifest not found: {MANIFEST}\n"
            "Run `python -m exam_eval.build_final_set --apply` from mathtypes_v0.2.0/ first."
        )
    problems, skipped = [], Counter()
    for r in csv.DictReader(open(MANIFEST, encoding="utf-8")):
        if r["source"] != "exam_eval":
            continue
        if min_failure_rate is not None and float(r["failure_rate"]) < min_failure_rate:
            skipped["below min-failure-rate"] += 1
            continue
        fmt = (r.get("answer_format") or "").strip()
        qt = FORMAT_TO_QTYPE.get(fmt)
        if qt is None:
            skipped[f"unhandled answer_format ({fmt!r})"] += 1
            continue
        img = REPO_ROOT / r["image_ref"]
        if not img.exists():
            skipped[f"image missing ({r['exam']})"] += 1
            continue
        safe_uid = r["uid"].replace(":", "__").replace("/", "_")
        exam_display = ee_config.EXAMS.get(r["exam"])
        problems.append({
            "source": "exam_eval",
            "uid": r["uid"],
            "source_label": exam_display.display_name if exam_display else r["exam"],
            "exam": r["exam"],
            "question_id": r["question_id"],
            "question_type": qt,
            "answer_format": fmt,
            "answer": r["correct_answer"],           # real ground truth -- used only for grading, never shown to the model
            "correct_answer": r["correct_answer"],
            "language": r.get("language") or "English",
            # How this paper labels its options. Drives the prompt's option
            # labels so the model answers in the same token space the key is
            # written in -- CSIR-NET numbers its choices, everything else
            # letters them. See jee_eval_runner.option_label_set().
            "option_labels": exam_display.option_labels if exam_display else "letters",
            "section_instructions": "",
            "image_filename": f"{safe_uid}.png",      # synthetic -- only used by make_qid_slug for a unique, readable folder name
            "image_path_abs": str(img),
            "failure_rate": float(r["failure_rate"]),
        })
    return problems, skipped


# ===================================================================
# GROUND-TRUTH GRADING (this script's own, layered on top of the reused
# compile/verify/self-correction machinery -- see module docstring)
# ===================================================================

def _extract_select_answer_label(steps: "list[dict]") -> "str | None":
    for step in reversed(steps):
        if step.get("type") in jer.SELECT_ANSWER_TYPES:
            return step.get("claimed_result", "")
    return None


# Steps whose claimed_result is the value the step produced, and so can carry
# the final answer to an Expression question. This is deliberately NOT every
# step type: `informal_step` and `translate_to_formal` are UNVERIFIED by
# construction, and accepting them would let a model skip the type system and
# assert its answer in prose -- scoring exactly what this pipeline exists to
# stop counting. See ANSWER_BEARING_UNVERIFIED for the permissive variant.
ANSWER_BEARING_STEP_TYPES = {
    # A verdict terminal, for questions whose answer IS a yes/no determination
    # rather than a value. Verified (see verifier.verify_verdict), so it belongs
    # here rather than in ANSWER_BEARING_UNVERIFIED -- without it the CMI
    # questions keyed Yes/No/True/False could only be answered in prose, which
    # is why they scored 0 while every baseline scored 100.
    "state_verdict",
    "evaluate_expression", "rewrite_expression", "solve_equation",
    "solve_linear", "solve_polynomial", "solve_inequality",
    "evaluate_integral_equation", "evaluate_contour_integral",
    "rearrange_equation", "factor_polynomial", "substitute_value",
    "substitute_into_equation", "substitute_subexpression_into_equation",
    "apply_theorem", "apply_function_to_both_sides",
}
ANSWER_BEARING_UNVERIFIED = {"informal_step", "translate_to_formal"}

# Whether an UNVERIFIED informal_step may carry the final answer, when the
# caller does not say. True because some questions have no formal type that can
# express their answer at all -- CMI's "is S a PID? / Yes" proof questions are
# the clear case -- so under a formal-only policy those are unanswerable by
# construction rather than by the model's failure.
#
# The cost is real and belongs in the paper: a cell counted this way was NOT
# machine-verified, and nothing distinguishes "no type could express it" from
# "a type existed and the model used prose anyway". compute_intervals.py's
# --claim-policy formal reproduces the strict number, and its failure-mode
# table reports the informal_only share directly, so the size of what this
# admits stays visible instead of being folded into the headline.
DEFAULT_ALLOW_UNVERIFIED = True

_ASSIGN_LHS = re.compile(r"^\s*[A-Za-z][A-Za-z0-9_]*(\s*(\(|_|\^)[^=]*)?\s*=(?!=)")


def strip_assignment_lhs(text: str) -> str:
    """'y = x**2 + 1' -> 'x**2 + 1'; 'x*y - x = 0' -> unchanged.

    A claim is written as an assignment whenever the model names the quantity it
    solved for, but an Expression answer key is usually the bare value. Only a
    lone identifier (optionally subscripted or applied, e.g. `f(x)`) counts as a
    name; anything with an operator on the left is a real equation -- a locus or
    a constraint -- and must be compared whole. Applied to BOTH the claim and
    the key, so this normalises notation rather than searching for a match.
    """
    if not text or text.count("=") != 1:
        return text
    return text.split("=", 1)[1].strip() if _ASSIGN_LHS.match(text) else text


def _extract_expression_result(steps: "list[dict]", allow_unverified: bool = False) -> "str | None":
    """Last PASSing answer-bearing step's claimed_result, for Expression keys.

    Expression questions used to route into jee_eval_runner._extract_numeric_result,
    whose whitelist is four numeric step types. On JEE and TMUA that is harmless
    -- neither exam has a single Expression-keyed question -- but CMI, IME and
    ITA are mostly Expression, and there the model's final claim usually lands on
    `rewrite_expression` or `solve_equation`. Those returned None and the cell
    was scored wrong without its answer ever being compared to the key.
    """
    for step in reversed(steps):
        t, status = step.get("type"), step.get("status")
        if t in ANSWER_BEARING_STEP_TYPES and status == "PASS":
            got = (step.get("claimed_result") or "").strip()
            if got:
                return got
        if allow_unverified and t in ANSWER_BEARING_UNVERIFIED:
            got = (step.get("claimed_result") or "").strip()
            if got:
                return got
    return None


def extract_claimed_answer_text(report: "dict | None", question_type: str,
                                 allow_unverified: "bool | None" = None) -> "str | None":
    """Pulls the model's final claimed value out of a verification report's
    step_results, in whatever form exam_eval.scoring's comparators expect.
    Grades whatever the model claimed regardless of that step's own PASS/FAIL
    status EXCEPT for Numerical/Expression, where only PASSing steps count -- a
    self-contradictory final computation isn't treated as a real claim."""
    if allow_unverified is None:
        allow_unverified = DEFAULT_ALLOW_UNVERIFIED
    if not report:
        return None
    steps = report.get("step_results", [])
    if not steps:
        return None

    if question_type in ("MCQ-Single", "Matching"):
        return _extract_select_answer_label(steps)
    if question_type == "MCQ-Multiple":
        return jer._extract_select_answer_multiple_result(steps)
    if question_type == "Numerical":
        return jer._extract_numeric_result(steps)
    if question_type == "Expression":
        # Expression extractor FIRST. _extract_numeric_result is JEE's, and its
        # whitelist is a handful of numeric step types, so on an Expression
        # derivation it returns the last `evaluate_expression` -- which is
        # usually an INTERMEDIATE, several steps before the answer and often
        # still in a substitution variable the model introduced. Running it
        # first meant that intermediate silently outranked the model's actual
        # final claim: on ime_2025_26_discursiva_0003 it graded
        # "4 / ((1 - s) * (1 + s)**2)" while the model had claimed
        # "(1 - sqrt(a))*(1 + sqrt(a))**2", which is the right answer. Every
        # step in that derivation PASSed; nothing was wrong except the order of
        # these two calls. Measured over the stored IME/ITA runs, the two
        # extractors disagree on 30-60% of Expression cells.
        return (_extract_expression_result(steps, allow_unverified)
                or jer._extract_numeric_result(steps))
    return None


def score_claim(claimed: str, correct_answer: str, answer_format: str) -> dict:
    """Score one extracted claim against the key, via exam_eval.scoring.

    Synthesizes the "Final Answer: <x>" line score_response expects, and for
    Expression keys normalises an assignment on BOTH sides first, so a claim
    written `y = x**2 + 1` is compared against a key written `x**2 + 1` on its
    value rather than failing to parse as an equation and falling through to a
    string comparison.
    """
    fmt = (answer_format or "").strip()
    if fmt == "Expression":
        claimed = strip_assignment_lhs(claimed)
        correct_answer = strip_assignment_lhs(correct_answer)
    elif fmt in ("SingleLetter", "MultiLetter"):
        # Put the claim in the key's label space before comparing. Needed for
        # cells produced before the prompt learned each paper's own option
        # labels, which answer A/B/C/D on CSIR-NET against a 1/2/3/4 key; a
        # no-op everywhere else. Here rather than only in grade_against_truth
        # because compute_intervals.py re-derives its own verdict through
        # score_claim and bypasses the stored `graded` field entirely -- so
        # putting it in one place and not the other made the result tables
        # disagree with the results tree they were built from.
        claimed = align_label_space(claimed, correct_answer)
    return ee_scoring.score_response(f"Final Answer: {claimed}", correct_answer,
                                     answer_format, 1.0, 0.0)


# Positional letter -> digit translation, for re-grading results produced
# BEFORE the prompt learned each paper's own option labels.
#
# Until that fix, the MathTypes template said "the four options (A, B, C, D)"
# for every exam. On CSIR-NET, which numbers its options and keys them 1/2/3/4,
# the model relabelled the paper's options positionally and answered `D` where
# the key said `4` -- so all 240 stored cells scored wrong no matter what they
# reasoned. The mapping is positional and it is the one the papers themselves
# print: CSIR's diagram questions list their options as "1. A  2. B  3. C  4. D".
#
# This is ONLY valid for cells written under the letter-forcing prompt. Runs
# made after the fix already answer in digits and must not be touched, which is
# why it is an explicit opt-in flag on regrade_results.py rather than automatic.
_LEGACY_LETTER_TO_DIGIT = {"A": "1", "B": "2", "C": "3", "D": "4",
                           "E": "5", "F": "6", "G": "7", "H": "8"}


def _label_tokens(text: str) -> "list[str]":
    return [t for t in (s.strip().strip("[]'\"() ")
                        for s in re.split(r"[,\s]+", str(text or ""))) if t]


def remap_letter_labels_to_digits(claim: str) -> str:
    """'D' -> '4'; "['B', 'D']" -> '2,4'. Non-label text is passed through."""
    if claim is None:
        return claim
    toks = _label_tokens(claim)
    out = [_LEGACY_LETTER_TO_DIGIT.get(t.upper(), t) for t in toks]
    return ",".join(out) if out else claim


def align_label_space(claim: str, correct_answer: str) -> str:
    """Translate a letter-labelled claim into a digit-labelled key's space.

    Self-describing rather than flag-driven: a paper labels its options ONE
    way, so a claim written A/B/C/D against a key written 1/2/3/4 is prima
    facie in the wrong space, and the positional reading is the only sensible
    one -- it is the mapping CSIR's own diagram questions print ("1. A  2. B").

    Being a mismatch test rather than a switch means it is a no-op on runs made
    after the prompt learned each paper's labels (those claims are already
    digits, so there is nothing to map) and on every letter-keyed exam. So the
    same code is correct for a tree holding both generations of run, which a
    flag could not be.

    Deliberately narrow: BOTH sides must be pure label tokens, the key all
    digits and the claim all letters. `N/A`, an expression and a number are all
    left alone.
    """
    key_toks = _label_tokens(correct_answer)
    claim_toks = _label_tokens(claim)
    if not key_toks or not claim_toks:
        return claim
    if not all(t.isdigit() for t in key_toks):
        return claim
    if not all(len(t) == 1 and t.upper() in _LEGACY_LETTER_TO_DIGIT for t in claim_toks):
        return claim
    return remap_letter_labels_to_digits(claim)


def grade_against_truth(result: dict, problem: dict,
                        relabel_claim=None) -> dict:
    """Independent ground-truth grading via exam_eval.scoring, reusing its
    exact comparators (SingleLetter/MultiLetter/Number/Expression) so this
    number is directly comparable to exam_eval/run_hardset.py's baseline.
    Synthesizes a "Final Answer: <x>" line from the extracted claimed value
    since scoring.score_response expects that convention, not a raw value."""
    qt = problem.get("question_type", "MCQ-Single")
    # The shared resolver, not this module's own QTYPE_TO_FORMAT. Those two
    # were the same mapping applied by only one of the three grading paths,
    # which is what made the JEE tax unreportable -- see exam_eval/scoring.py's
    # ANSWER-FORMAT RESOLUTION block. QTYPE_TO_FORMAT stays above because
    # load_* still uses it in the other direction, to phrase the prompt.
    answer_format = ee_scoring.resolve_answer_format(
        problem.get("answer_format", ""), qt)
    correct_answer = problem.get("answer", "")

    last_report = None
    for p in reversed(result.get("passes", [])):
        if "report_data" in p:
            last_report = p["report_data"]
            break

    claimed = extract_claimed_answer_text(last_report, qt)
    if claimed is None or claimed == "":
        return {"status": "no_answer", "extracted_answer": None, "is_correct": False, "score": 0.0}
    # `relabel_claim` translates the claim into the key's label space. Only
    # ever passed when re-grading results written under a prompt that forced a
    # different labelling than the paper's own -- see
    # remap_letter_labels_to_digits. The RAW claim is what gets recorded as
    # extracted_answer, so the stored cell still shows what the model wrote.
    scored_claim = relabel_claim(claimed) if relabel_claim else claimed
    scored = score_claim(scored_claim, correct_answer, answer_format)
    if relabel_claim and scored_claim != claimed:
        scored["extracted_answer"] = claimed
        scored["relabelled_for_scoring"] = scored_claim
    return scored


# ===================================================================
# AGGREGATION (layers graded_accuracy on top of jer.aggregate_single_run)
# ===================================================================

def aggregate_graded(results: "list[dict]") -> dict:
    evaluated = [r for r in results if r.get("final_verdict") != "SKIPPED"]
    n = len(evaluated)
    if n == 0:
        return {"n": 0, "graded_correct": 0, "graded_accuracy": 0.0}
    correct = sum(1 for r in evaluated if r.get("graded", {}).get("is_correct"))
    by_source: "dict[str, Counter]" = defaultdict(Counter)
    for r in evaluated:
        src = r.get("source", "?")
        by_source[src]["n"] += 1
        if r.get("graded", {}).get("is_correct"):
            by_source[src]["correct"] += 1

    # A cell whose final derivation collapsed was answered somewhere the
    # symbolic engine could not see, so its correctness -- right or wrong --
    # says nothing about the type system. `graded_accuracy` counts those;
    # `grounded_accuracy` is the same number over derivations that actually
    # submitted their reasoning for checking, and `ungrounded` is how many
    # cells the difference rests on.
    def collapsed(r):
        passes = r.get("passes") or []
        return bool(passes and (passes[-1].get("derivation") or {}).get("vacuous"))

    grounded = [r for r in evaluated if not collapsed(r)]
    g_correct = sum(1 for r in grounded if r.get("graded", {}).get("is_correct"))
    return {
        "n": n,
        "graded_correct": correct,
        "graded_accuracy": correct / n,
        "ungrounded": n - len(grounded),
        "grounded_n": len(grounded),
        "grounded_correct": g_correct,
        "grounded_accuracy": g_correct / len(grounded) if grounded else 0.0,
        "by_source": {
            s: {"n": c["n"], "correct": c["correct"], "accuracy": c["correct"] / c["n"] if c["n"] else 0.0}
            for s, c in by_source.items()
        },
    }


def print_graded_summary(label: str, agg: dict) -> None:
    print(f"  [{label}] graded accuracy (vs official key): "
          f"{agg['graded_correct']}/{agg['n']} = {agg['graded_accuracy']*100:.1f}%")
    if agg.get("ungrounded"):
        print(f"      of which {agg['ungrounded']} cell(s) had a collapsed derivation; "
              f"grounded accuracy = {agg['grounded_correct']}/{agg['grounded_n']} "
              f"= {agg['grounded_accuracy']*100:.1f}%")
    for s, d in sorted(agg.get("by_source", {}).items()):
        print(f"      {s:12s} {d['correct']:4d}/{d['n']:<4d} = {d['accuracy']*100:5.1f}%")


# ===================================================================
# API-FAILURE REPAIR (--fix)
# ===================================================================
# A question whose LLM call died is NOT the same as a question the model got
# wrong, but on disk they look alike: evaluate_problem returns a result dict
# either way, run_one writes result.json either way, and compute_resume_state
# counts any question with a result.json as finished. So a transport error
# gets baked in permanently -- the question is scored as a failure forever and
# no amount of re-running the same --run-tag will retry it.
#
# --fix is the repair path: find those cells, delete them, and re-run just
# them in place. Only genuine API failures qualify. INCORRECT, COMPILE_ERROR
# and SEMANTIC errors are real model results and are never touched -- deleting
# those would be silently rerolling the dice until the model got lucky, which
# would bias every number this eval produces.


def is_api_failure(result: dict) -> bool:
    """True if this result was cut short by an API/transport error rather than
    by the model being wrong.

    Two distinct shapes, both worth repairing:
      1. Pass 1 died     -> final_verdict == "LLM_ERROR", nothing was solved.
      2. A correction    -> the pass loop breaks early, so final_verdict keeps
         pass died          the last GOOD verdict (e.g. COMPILE_ERROR) and the
                            cell looks like an ordinary model failure even
                            though the model was denied its remaining
                            correction attempts by the transport, not by the
                            grader. Subtle, and the reason this checks every
                            pass rather than just final_verdict.
    """
    if result.get("final_verdict") == "LLM_ERROR":
        return True
    for pa in result.get("passes", []):
        if pa.get("verdict") == "LLM_ERROR" or pa.get("error"):
            return True
    return False


def load_results_by_run(model_base_dir: Path, problems: "list[dict]",
                        num_runs: int) -> "dict[int, list[dict]]":
    """run_num -> loaded result.json dicts, for runs 1..num_runs that exist.

    compute_resume_state returns these too, but not on its "complete" /
    "needs_aggregate_only" branches -- and those are exactly the branches
    --fix has to be able to act on, since a run full of LLM_ERRORs reads as
    complete. So load them independently rather than depending on which
    branch the resume scan happened to take.
    """
    slugs = {jee_data.make_qid_slug(p) for p in problems}
    out: "dict[int, list[dict]]" = {}
    for run_num in range(1, num_runs + 1):
        run_dir = model_base_dir / f"run_{run_num}"
        if not run_dir.exists():
            continue
        results = []
        for prob_dir in sorted(run_dir.iterdir()):
            if not prob_dir.is_dir() or prob_dir.name not in slugs:
                continue
            rp = prob_dir / "result.json"
            if rp.exists():
                results.append(json.loads(rp.read_text(encoding="utf-8")))
        out[run_num] = results
    return out


def scan_missing_questions(model_base_dir: Path, problems: "list[dict]",
                           num_runs: int) -> "dict[int, list[int]]":
    """run_num -> dataset indices that have no result.json yet, for existing runs.

    Read-only counterpart to the missing-question half of
    jer.compute_resume_state. That function cannot be used for a preview
    because it has side effects -- it deletes cold partial folders and
    rewrites run_summary.json -- and a --dry-run must do neither.

    The case this exists for: the eval manifest grew. Lowering a per-exam
    cutoff in exam_eval/build_final_set.py adds rows, and since `problems` is
    re-read from the manifest on every invocation, questions that never
    existed when a run was made now read as missing from it. The ordinary
    resume path already backfills them; this just makes that visible before
    any money is spent.
    """
    slug_to_idx = {jee_data.make_qid_slug(p): i for i, p in enumerate(problems)}
    out: "dict[int, list[int]]" = {}
    for run_num in range(1, num_runs + 1):
        run_dir = model_base_dir / f"run_{run_num}"
        if not run_dir.exists():
            continue
        done = {p.name for p in run_dir.iterdir()
                if p.is_dir() and (p / "result.json").exists()}
        missing = sorted(i for s, i in slug_to_idx.items() if s not in done)
        if missing:
            out[run_num] = missing
    return out


def scan_api_failures(results_by_run: "dict[int, list[dict]]",
                      problems: "list[dict]") -> "dict[int, list[int]]":
    """run_num -> sorted dataset indices whose stored result is an API failure."""
    slug_to_idx = {jee_data.make_qid_slug(p): i for i, p in enumerate(problems)}
    out: "dict[int, list[int]]" = {}
    for run_num, results in sorted(results_by_run.items()):
        idxs = sorted(
            slug_to_idx[r["problem_id"]]
            for r in results
            if r.get("problem_id") in slug_to_idx and is_api_failure(r)
        )
        if idxs:
            out[run_num] = idxs
    return out


def purge_api_failures(model_base_dir: Path, problems: "list[dict]",
                       fix_map: "dict[int, list[int]]",
                       results_by_run: "dict[int, list[dict]]") -> int:
    """Delete the failed question folders so _run_batch writes them fresh, and
    drop their stale results from results_by_run so the rebuilt run_summary
    doesn't count both the old error and the new attempt."""
    removed = 0
    for run_num, idxs in fix_map.items():
        doomed = {jee_data.make_qid_slug(problems[i]) for i in idxs}
        for slug in doomed:
            prob_dir = model_base_dir / f"run_{run_num}" / slug
            if prob_dir.exists():
                shutil.rmtree(prob_dir)
                removed += 1
        results_by_run[run_num] = [
            r for r in results_by_run.get(run_num, [])
            if r.get("problem_id") not in doomed
        ]
    return removed


def write_run_summary(run_dir: Path, model_litellm_id: str, run_num: int,
                      results: "list[dict]", stats: dict) -> None:
    """Persist run_summary.json for a batch we just finished.

    This module never wrote it: only jer.compute_resume_state did, from
    whatever happened to be on disk when it scanned. So after every run the
    file lagged reality until the NEXT invocation rebuilt it -- harmless in
    isolation (nothing reads it; the authoritative outputs are the per-question
    result.json files and aggregate.json) but actively misleading right after
    a --fix, which is exactly when someone opens it to check what was repaired.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_summary.json").write_text(json.dumps({
        "model": model_litellm_id,
        "run_number": run_num,
        "timestamp": datetime.now().isoformat(),
        "stats": stats,
        "results": results,
    }, indent=2, default=str), encoding="utf-8")


def merge_into_backfill(backfill: "list[tuple[int, list[int]]]",
                        fix_map: "dict[int, list[int]]") -> "list[tuple[int, list[int]]]":
    """Union the repair set into the resume scan's own backfill list, so one
    pass handles both 'never ran' and 'ran but the API died', in run order."""
    merged: "dict[int, set]" = {n: set(idx) for n, idx in backfill}
    for run_num, idxs in fix_map.items():
        merged.setdefault(run_num, set()).update(idxs)
    return [(n, sorted(merged[n])) for n in sorted(merged)]


def report_api_failures(model_slug: str, problems: "list[dict]",
                        fix_map: "dict[int, list[int]]") -> None:
    total = sum(len(v) for v in fix_map.values())
    if not total:
        print(f"  [{model_slug}] --fix: no API failures found.")
        return
    print(f"  [{model_slug}] --fix: {total} cell(s) failed on API errors, across "
          f"{len(fix_map)} run(s):")
    for run_num, idxs in sorted(fix_map.items()):
        print(f"    run_{run_num}: {len(idxs)} cell(s)")
        for i in idxs:
            print(f"       {jee_data.make_qid_slug(problems[i])}")


# ===================================================================
# KEY POOL (one worker per key; see exam_eval/keys.py)
# ===================================================================
# The unit of parallelism is the PROBLEM, not the call: a worker checks out
# one key and keeps it for that problem's entire pass-1-plus-corrections
# conversation, so no two derivations ever interleave on the same key. That
# matters beyond tidiness -- the correction loop is a single growing message
# thread, and providers rate-limit per key on input tokens, so splitting one
# problem's passes across keys would spread a conversation's cost around
# unpredictably while giving no extra throughput.

_print_lock = threading.Lock()


def build_key_pool(provider: str) -> "ee_keys.KeyPool | None":
    """This provider's pool of numbered keys, or None if none are set.

    Numbered keys (GEMINI_API_KEY_1, GEMINI_API_KEY_2, ...) are what makes
    the fan-out safe, so their absence means there is nothing to fan out
    over: the run stays single-threaded on whatever plain env var
    jee_eval_runner._resolve_api_key finds, exactly as before this was
    parallel. Unlike keys.build_pools this never raises for an empty pool --
    a missing numbered key here is a slower run, not a broken one.
    """
    if provider not in ee_config.PROVIDER_KEY_ENV_PREFIX:
        return None
    found = ee_keys.discover_keys(provider)
    return ee_keys.KeyPool(provider, found) if found else None


# ===================================================================
# PER-PROBLEM RUN (thin wrapper around jer.evaluate_problem that adds
# grading and re-persists the augmented result.json)
# ===================================================================

def run_one(model_litellm_id: str, problem: dict, registry: dict, system_prompt: str,
            max_corrections: int, run_dir: Path, skip_images: bool,
            api_key: "str | None" = None, prompt_variant: str = "default") -> dict:
    slug = jee_data.make_qid_slug(problem)
    result = jer.evaluate_problem(
        model=model_litellm_id, problem=problem, registry=registry,
        system_prompt=system_prompt, max_corrections=max_corrections,
        output_dir=str(run_dir), skip_images=skip_images, api_key=api_key,
        prompt_variant=prompt_variant,
        answer_check=((lambda rep, _qt=problem.get("question_type", "MCQ-Single"):
                       no_answer_message(rep, _qt))
                      if FIXES["require_answer"] else None),
    )
    result["source"] = problem.get("source")
    result["uid"] = problem.get("uid")
    result["exam"] = problem.get("exam")
    # Stamped on every cell so a tree holding two prompt generations can be
    # told apart -- and so the resume guard can refuse to top up a run made
    # under one prompt with cells made under another.
    result["prompt_variant"] = prompt_variant
    result["prompt_signature"] = run_signature(prompt_variant)
    result["method_fixes"] = dict(FIXES)
    result["graded"] = grade_against_truth(result, problem)

    prob_dir = run_dir / slug
    if prob_dir.exists():
        (prob_dir / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


# ===================================================================
# CLI
# ===================================================================

def main():
    import argparse
    ap = argparse.ArgumentParser(description="MathTypes hard-subset evaluation runner")
    ap.add_argument("--models", default=",".join(DEFAULT_MATHTYPES_MODEL_SLUGS),
                     help=f"comma-separated exam_eval model slugs. Known: {list(ee_config.MODELS)}")
    ap.add_argument("--exams", default=None,
                    help="comma-separated exam filter, e.g. 'jee_advanced,oxford_tmua'. "
                         "Cuts across --sources: oxford_tmua and the other newer exams live "
                         "inside exam_eval, so without this, reaching 6 TMUA rows means "
                         "running all 127 exam_eval rows. Implies whichever sources are "
                         "needed, so --sources can be left alone. Aliases accepted "
                         "(tmua, jee, cmi, ime, ita, csir).")
    ap.add_argument("--sources", default="exam_eval,jee_advanced",
                     help="comma-separated: exam_eval,jee_advanced")
    ap.add_argument("--min-failure-rate", type=float, default=None,
                     help="exam_eval rows only: drop below this prior failure rate")
    ap.add_argument("--registry", default=None,
                    help="force ONE registry for every exam, overriding the per-exam "
                         "mapping (pipeline/config.py SESSIONS). For ablations only -- a "
                         "normal multi-exam run should leave this unset.")
    ap.add_argument("--run-tag", default=None,
                     help="write every exam in scope to THIS tag instead of its own. "
                          "Checked against the exams being run: a tag that does not name "
                          "them, or one custom tag spanning several exams, is refused "
                          "(see resolve_run_tags). Omit it and each exam writes to its own "
                          "tag, which is what keeps one exam's cells out of another's tree.")
    ap.add_argument("--force-tag", action="store_true",
                     help="write to --run-tag even when it does not name the exams in scope, "
                          "or spans several of them. For ablations and re-analysis tags.")
    ap.add_argument("--no-answer-header", action="store_true",
                    help="method fix: drop the @correct_answer directive from the system "
                         "prompt. Writes to <production tag>" + FIX_TAG_SUFFIX[(True, True)]
                         + " (with --require-answer).")
    ap.add_argument("--require-answer", action="store_true",
                    help="method fix: a clean pass with no gradeable answer (e.g. zero "
                         "steps) is NO_ANSWER and gets corrected, instead of CORRECT.")
    ap.add_argument("--generic-feedback", action="store_true",
                    help="control arm C2 (paper/llm-reviews/TRIAGE.md): after a verifier "
                         "rejection, the correction pass is told only that the program "
                         "contains an error, not which step failed or why. Same trigger, "
                         "same budget. Writes to <tag>" + GENERIC_FEEDBACK_SUFFIX
                         + "; combine with --no-answer-header --require-answer to match "
                         "a model whose Table 3 row is the dropped-header run.")
    ap.add_argument("--num-runs", type=int, default=1)
    ap.add_argument("--max-corrections", type=int, default=3)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--prompt-variant", default="auto",
                    choices=["auto"] + list(prompt_variants.VARIANT_TAILS),
                    help="which system-prompt variant to send. 'auto' (default) uses "
                         "prompt_variants.PROMPT_VARIANT_FOR_MODEL, which today means "
                         "'grounded' for qwen-3-8-27b and the stock prompt for every "
                         "other model. Pass an explicit name to force one variant on "
                         "every model in the run (for ablations).")
    ap.add_argument("--archive-existing", action="store_true",
                    help="before running, MOVE this model's existing cells for each tag "
                         "in scope into <tag>/_archive/<model>__<variant>__<timestamp>/ "
                         "and start from run_1. Use this when re-running a model under a "
                         "new --prompt-variant: the old cells are kept intact and out of "
                         "the way instead of being resumed into or overwritten.")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--delay", type=float, default=1.0,
                    help="seconds a key rests between problems (per key, not global)")
    ap.add_argument("--max-workers", type=int, default=0,
                    help="cap problems in flight below the key count, for a provider "
                         "whose rate limit bites before the keys run out. "
                         "0 (default) = one worker per discovered key.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--restart", action="store_true",
                     help="ignore any existing runs on disk and start fresh from run_1 "
                          "(default: auto-detect existing run_N dirs for this model/run-tag, "
                          "skip whatever's already complete, backfill any partial run, and "
                          "continue forward -- e.g. one run already done + --num-runs 3 does "
                          "runs 2 and 3 only)")
    ap.add_argument("--fix", action="store_true",
                     help="retry only the questions whose stored result was an API "
                          "failure (LLM_ERROR in any pass), in place, across every "
                          "existing run 1..--num-runs. Questions the model simply got "
                          "wrong (INCORRECT / COMPILE_ERROR / SEMANTIC) are never "
                          "touched -- rerolling those would bias the eval. Combines "
                          "with the ordinary resume, so `--fix --num-runs 5` repairs "
                          "runs 1-3 and then runs 4 and 5. The resume half also "
                          "backfills questions the manifest has gained since a run was "
                          "made (e.g. after relaxing a per-exam cutoff in "
                          "exam_eval/build_final_set.py), filling them into every "
                          "existing run rather than only future ones. Pair with "
                          "--dry-run to see both without spending anything.")
    ap.add_argument("--aggregate-only", action="store_true",
                     help="skip API calls; just re-aggregate existing results_hardset_mathtypes/<run-tag>")
    ap.add_argument("--enforce-comment-budget", action="store_true",
                    help="make exceeding the comment budget cost a correction "
                         "attempt. The budget is stated in the prompt either way; "
                         "without this it is only recorded (over_budget_rate), so "
                         "a run can report violations before the rule changes "
                         "outcomes.")
    ap.add_argument("--no-grounding-gate", action="store_true",
                    help="do NOT spend a correction attempt on a derivation that "
                         "collapsed into comments (jee_eval_runner.GROUNDING_GATE). "
                         "The gate is on by default; turn it off to reproduce runs "
                         "made before it existed, or to ablate it.")
    args = ap.parse_args()

    FIXES["no_answer_header"] = args.no_answer_header
    FIXES["require_answer"] = args.require_answer
    FIXES["generic_feedback"] = args.generic_feedback
    if args.generic_feedback:
        jer.FEEDBACK_MODE = "generic"
        print("  feedback: GENERIC after verifier rejections (control arm C2)")
    if fix_suffix():
        print(f"  method fixes: {FIXES}  ->  tags get suffix {fix_suffix()!r}")

    if args.no_grounding_gate:
        jer.GROUNDING_GATE = False
        print("  grounding gate: OFF (collapsed derivations keep a CORRECT verdict)")
    if args.enforce_comment_budget:
        jer.COMMENT_BUDGET_ENFORCED = True
        print("  comment budget: ENFORCED (over-budget costs a correction attempt)")

    model_slugs = [s.strip() for s in args.models.split(",") if s.strip()]
    for s in model_slugs:
        if s not in ee_config.MODELS:
            raise SystemExit(f"unknown model slug '{s}'. Known: {list(ee_config.MODELS)}")
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]

    exams = resolve_exams(args.exams) if args.exams else None
    if exams is not None:
        # An exam filter implies its sources, so `--exams jee_advanced,oxford_tmua`
        # works without also restating --sources (and never silently loads a
        # source whose exams were all filtered out again).
        sources = sorted({SOURCE_FOR_EXAM[e] for e in exams})
        print(f"  exam filter: {', '.join(exams)}  ->  sources: {', '.join(sources)}")

    print(f"{'='*60}\n  Loading problems...\n{'='*60}")
    problems: "list[dict]" = []
    if "jee_advanced" in sources:
        jee_problems = load_jee_advanced_problems()
        print(f"  jee_advanced: {len(jee_problems)} problem(s)")
        problems += jee_problems
    if "exam_eval" in sources:
        ee_problems, skipped = load_exam_eval_problems(args.min_failure_rate)
        print(f"  exam_eval: {len(ee_problems)} problem(s)")
        for k, v in skipped.most_common():
            print(f"    skipped {v:4d}  {k}")
        problems += ee_problems

    if exams is not None:
        before = len(problems)
        problems = [p for p in problems if p.get("exam") in exams]
        print(f"  exam filter kept {len(problems)}/{before} problem(s): "
              f"{dict(Counter(p.get('exam') for p in problems))}")
        if not problems:
            raise SystemExit(f"no problems matched --exams {args.exams!r}")

    if args.limit:
        problems = problems[:args.limit]

    qt_counts = Counter(p.get("question_type") for p in problems)
    src_counts = Counter(p.get("source") for p in problems)
    print(f"\n  Total problems: {len(problems)}   by source: {dict(src_counts)}")
    print(f"  Question types: {dict(qt_counts)}")

    exams_present = sorted({p.get("exam") for p in problems})
    registries = load_registries(exams_present, args.registry)
    print("  Registries (one per exam family):")
    for exam in exams_present:
        reg, _ = registries[exam]
        rel = registry_path_for_exam(exam) if not args.registry else Path(args.registry)
        print(f"    {exam:24s} {len(reg['types']):>3} types  {len(reg['known_theorems']):>3} theorems  "
              f"scope={reg.get('scope')}  {rel}")
    print(f"  Models: {model_slugs}")
    print(f"  Runs: {args.num_runs}   Max corrections: {args.max_corrections}")

    # Resolved HERE, above the --dry-run return, so a dry run validates the tag
    # -- which is exactly when you want to be told the tag is wrong, rather than
    # after the cells have been written somewhere nothing reads.
    tags = resolve_run_tags(args.run_tag, exams_present, force=args.force_tag)
    print("\n  Run tags (one per exam"
          + (", overridden by --run-tag" if args.run_tag else ", auto-selected") + "):")
    for exam in exams_present:
        n = sum(1 for p in problems if p["exam"] == exam)
        print(f"    {exam:24s} -> {tags[exam]:28s} {n:4d} problem(s)")

    # --dry-run alone previews the prompt and stops here. --fix --dry-run is a
    # different question ("what WOULD be retried?"), which can only be answered
    # per model further down, so that combination falls through instead.
    if args.dry_run and not args.fix:
        print("\n[DRY RUN] No LLM calls will be made.\n")
        # Which prompt each model would actually be sent, and whether that
        # conflicts with what is already stored -- both worth knowing BEFORE
        # spending, which is the only reason to run --dry-run at all.
        print("  Prompt variant per model:")
        for _slug in model_slugs:
            _v = prompt_variants.resolve_variant(_slug, args.prompt_variant)
            _marks = []
            for _exam in exams_present:
                _mb = RESULTS_ROOT / tags[_exam] / ee_config.MODELS[_slug].slug
                _stale = stored_variants(_mb) - {run_signature(_v)}
                if _stale:
                    _marks.append(_exam + ":" + "+".join(sorted(_stale)))
            _note = ""
            if _marks:
                _note = ("   [stored cells differ -> needs --archive-existing "
                         "or --restart: " + ", ".join(_marks) + "]")
            print(f"    {_slug:24s} -> {_v}{_note}")
        print()
        if problems:
            p = problems[0]
            # The registry this problem WOULD be compiled against, so the
            # preview shows the prompt the run will actually send -- which
            # is the whole point of looking at it before spending.
            user_msg = jer.build_user_message(
                p, skip_images=args.no_vision, registry=registries[p["exam"]][0])
            slug = jee_data.make_qid_slug(p)
            print(f"Sample user prompt for {slug} (source={p['source']}):")
            if isinstance(user_msg, list):
                for block in user_msg:
                    if block.get("type") == "text":
                        print(block["text"])
                    else:
                        print("[IMAGE: base64 encoded]")
            else:
                print(user_msg)
        return

    if args.dry_run and args.fix:
        print("[DRY RUN + --fix] Reporting repairable cells only; "
              "no LLM calls, no deletions.")

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    # One partition per exam, each into its own tag (resolved and validated
    # above). A tag holding exactly one exam is what makes a misfiled cell
    # visible: `aggregate.json` for that tag can no longer quietly average two
    # exams together.
    by_tag: "dict[str, list[dict]]" = defaultdict(list)
    for p in problems:
        by_tag[tags[p["exam"]]].append(p)

    all_skipped: "list[tuple[str, str]]" = []
    for tag, tag_problems in by_tag.items():
        if len(by_tag) > 1:
            exams_here = sorted({p["exam"] for p in tag_problems})
            print(f"\n{'#'*60}\n  TAG {tag}  ({', '.join(exams_here)}, "
                  f"{len(tag_problems)} problems)\n{'#'*60}")
        all_skipped += run_partition(args, RESULTS_ROOT / tag, tag_problems, model_slugs, registries)

    # A prompt-mismatch skip on one tag used to raise SystemExit and take
    # every tag after it down too -- so this is printed at the very end,
    # covering every tag, rather than the process just stopping wherever the
    # first collision happened.
    if all_skipped:
        print(f"\n{'!'*60}\n  {len(all_skipped)} (tag, model) pair(s) SKIPPED -- prompt mismatch:")
        for _tag, _slug in all_skipped:
            print(f"    {_tag:32s} {_slug}")
        print("  Re-run with --archive-existing or --restart to cover these.")
        print('!'*60)
        raise SystemExit(1)



def stored_variants(model_base_dir: Path) -> "set[str]":
    """Prompt variants the cells already on disk were produced under.

    A cell written before `prompt_variant` existed has no such field; those
    were all produced with the stock prompt, so they read as "default" rather
    than as unknown. That is what makes the guard in run_partition correct for
    a tree that predates this flag.
    """
    seen: "set[str]" = set()
    if not model_base_dir.exists():
        return seen
    for run_dir in model_base_dir.glob("run_*"):
        for prob_dir in run_dir.iterdir():
            rp = prob_dir / "result.json"
            if not rp.exists():
                continue
            try:
                c = json.loads(rp.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            v = c.get("prompt_variant") or "default"
            # A cell with no signature predates variant_signature. For
            # "default" that is exactly today's default (its text never
            # changed), so it compares equal. For any other variant the cell
            # was written under an older definition of that name and must NOT
            # silently pool with the current one.
            seen.add(c.get("prompt_signature")
                     or (prompt_variants.variant_signature("default")
                         if v == "default" else prompt_variants.legacy_signature(v)))
    return seen


def archive_model_cells(model_base_dir: Path, new_variant: str) -> "Path | None":
    """Move a model's existing run_* dirs aside, intact, and return where.

    A MOVE, not a copy: leaving the originals in place is what would let the
    resume scan find them and top them up, which is the thing being avoided.
    The archive is named for the variant the OLD cells were written under (not
    the new one), since that is what a reader needs to tell two generations
    apart later.
    """
    runs = sorted(model_base_dir.glob("run_*"))
    if not runs:
        return None
    old = stored_variants(model_base_dir) or {"default"}
    # stored_variants returns SIGNATURES ("grounded:legacy", "default:6e340b9c")
    # and ':' is not a legal path character on Windows -- mkdir fails with
    # WinError 267 and the archive never happens. Sanitise rather than shorten,
    # so the directory name still says which generation it holds.
    label = "+".join(sorted(old)).replace(":", "-").replace("/", "-")[:80]
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    # Under RESULTS_ROOT/_archive/<tag>/, NOT inside the tag dir: every
    # analysis pass (compute_intervals._collect_fullape, the aggregate scan)
    # treats each child of a tag dir as a MODEL, so an `_archive` sibling of
    # qwen-3-8-27b would show up as a model named "_archive". Out here it is
    # unreachable from any tag in EXAM_TAGS.
    tag_dir = model_base_dir.parent
    dest = (tag_dir.parent / "_archive" / tag_dir.name
            / f"{model_base_dir.name}__{label}__{stamp}")
    dest.mkdir(parents=True, exist_ok=True)
    for r in runs:
        shutil.move(str(r), str(dest / r.name))
    for extra in ("aggregate.json", "run_summary.json"):
        p = model_base_dir / extra
        if p.exists():
            shutil.move(str(p), str(dest / extra))
    return dest


def run_partition(args, run_root, problems, model_slugs, registries):
    """Run every model over ONE partition of the problem set, into ONE tag.

    Split out of main() so a single invocation can write each exam to its own
    run tag. Everything below was previously inline in main() with `run_root`
    fixed at `RESULTS_ROOT / args.run_tag` and `problems` the whole set, which
    is what let a run launched without --exams file one exam's cells under
    another exam's tag -- valid results (the registry is resolved per exam,
    not per tag) but filed where nothing looks for them.

    Returns the (tag, model_slug) pairs skipped by the prompt-mismatch guard
    below, so a multi-exam invocation can report them all at the end instead
    of dying on the first one. A --exams jee,tmua,ime,ita,cmi,csir run that hit
    the guard on tmua used to raise SystemExit there and take ime, ita, cmi and
    csir down with it -- none of them stale, none of them even attempted,
    because the whole PROCESS exited, not just that tag. Skipping just this
    (tag, model) pair and continuing is what --exams was for in the first
    place: one exam's problem should not block every other exam's run.
    """

    skipped: "list[tuple[str, str]]" = []

    for slug in model_slugs:
        model = ee_config.MODELS[slug]
        model_base_dir = run_root / model.slug

        # Which prompt this model runs under, and the per-exam prompts built
        # from it. Resolved per MODEL rather than per exam because the variant
        # exists to compensate for one model's lack of a thinking channel, not
        # for anything about a syllabus (see prompt_variants).
        variant = prompt_variants.resolve_variant(slug, args.prompt_variant)
        model_prompts = {exam: prompt_variants.apply_variant(base, variant)
                         for exam, (_reg, base) in registries.items()}
        if variant != prompt_variants.DEFAULT_VARIANT:
            print()
            print(f"  [{model.slug}] prompt variant: {variant}")

        if args.archive_existing and model_base_dir.exists():
            dest = archive_model_cells(model_base_dir, variant)
            if dest:
                print(f"  [{model.slug}] archived existing cells -> {dest}")

        model_base_dir.mkdir(parents=True, exist_ok=True)

        # Refuse to top up a tree whose stored cells were made under a
        # different prompt. Silently mixing two prompt generations inside one
        # run_N is the failure this guard exists to prevent: the aggregate
        # would be an average over two different experiments, and nothing in
        # the output would say so.
        stale = stored_variants(model_base_dir) - {run_signature(variant)}
        if stale and not args.restart and not args.aggregate_only:
            print(
                f"\n  [{model.slug}] {run_root.name}: SKIPPING -- stored cells "
                f"were produced under prompt variant(s) {sorted(stale)}, but this run "
                f"uses {variant!r}.\n"
                "  Resuming would mix two prompt generations in one tag.\n"
                "  Re-run with --archive-existing (keeps the old cells under "
                "<tag>/_archive/) or --restart (overwrites them in place)."
            )
            skipped.append((run_root.name, model.slug))
            continue

        if args.aggregate_only:
            all_results = []
            for run_dir in sorted(model_base_dir.glob("run_*")):
                for prob_dir in run_dir.iterdir():
                    rp = prob_dir / "result.json"
                    if rp.exists():
                        all_results.append(json.loads(rp.read_text(encoding="utf-8")))
            print(f"\n[{model.slug}] {len(all_results)} cached result(s)")
            print_graded_summary(model.slug, aggregate_graded(all_results))
            continue

        pool = build_key_pool(model.provider)
        workers = pool.size if pool else 1
        if args.max_workers:
            workers = min(workers, args.max_workers)
        if pool:
            print(f"\n  [{model.slug}] provider {model.provider}: {pool.size} key(s), "
                  f"{workers} problem(s) in flight")
        else:
            print(f"\n  [{model.slug}] provider {model.provider}: no numbered keys "
                  f"({ee_config.PROVIDER_KEY_ENV_PREFIX.get(model.provider, '?')}_1, ...) "
                  "— running sequentially on the plain env key")

        run_stats_by_num: dict = {}
        results_by_run: dict = {}
        backfill: list = []
        next_fresh_run = 1

        if not args.restart:
            # Scanned BEFORE compute_resume_state, which has the side effect of
            # deleting partial (no result.json) folders -- a --dry-run must not
            # trigger that. Also before the "already complete -> skip" shortcut
            # below, since a run whose every cell is an LLM_ERROR reads as
            # perfectly complete to the resume scan. That is the whole problem.
            fix_map: "dict[int, list[int]]" = {}
            if args.fix:
                on_disk = load_results_by_run(model_base_dir, problems, args.num_runs)
                fix_map = scan_api_failures(on_disk, problems)
                report_api_failures(model.slug, problems, fix_map)
                if args.dry_run:
                    # Report BOTH things the real run would do: repair API
                    # failures, and backfill questions that were never run --
                    # including ones the manifest only gained after these runs
                    # were made. Previously only the first was shown, so a
                    # grown eval set looked like a no-op in preview.
                    n_retry = sum(len(v) for v in fix_map.values())
                    missing = scan_missing_questions(model_base_dir, problems, args.num_runs)
                    n_missing = sum(len(v) for v in missing.values())
                    print(f"  [{model.slug}] --dry-run: would retry {n_retry} failed cell(s) "
                          f"and backfill {n_missing} never-run cell(s); "
                          "nothing deleted, nothing called.")
                    for rn, idxs in sorted(missing.items()):
                        print(f"      run_{rn}: {len(idxs)} question(s) not yet run")
                    uniq = sorted({jee_data.make_qid_slug(problems[i])
                                   for idxs in missing.values() for i in idxs})
                    for s in uniq:
                        print(f"         {s}")
                    continue

            state = jer.compute_resume_state(model_base_dir, problems, args.num_runs, model.litellm_id)
            status = state[0]

            if status == "complete" and not fix_map:
                print(f"\n  [{model.slug}] already complete — skipping.")
                continue
            if status in ("complete", "needs_aggregate_only"):
                for i, st in enumerate(state[1], start=1):
                    run_stats_by_num[i] = st
                next_fresh_run = None
                # Neither of those two branches hands back the result dicts,
                # but a repair needs them to rebuild run_summary without the
                # errors it is deleting.
                if fix_map:
                    results_by_run = load_results_by_run(model_base_dir, problems, args.num_runs)
            else:
                results_by_run = state[1]
                backfill = state[2]
                next_fresh_run = state[3]

            if fix_map:
                n_purged = purge_api_failures(model_base_dir, problems, fix_map, results_by_run)
                print(f"  [{model.slug}] --fix: purged {n_purged} failed cell(s); re-running them.")
                backfill = merge_into_backfill(backfill, fix_map)
                for run_num in fix_map:
                    run_stats_by_num.pop(run_num, None)

        all_graded_results: "list[dict]" = []

        def _solve(idx, run_dir):
            """One problem, start to finish, on one checked-out key.

            Its progress output is buffered per-thread and returned rather
            than printed, because evaluate_problem reports incrementally
            (`slug: P1:... P2:...`) and N of those interleaving character by
            character is unreadable.
            """
            problem = problems[idx]
            api_key = pool.acquire() if pool else None
            buf = io.StringIO()
            try:
                with jer.capture_stdout(buf):
                    try:
                        registry, _base_prompt = registries[problem["exam"]]
                        system_prompt = model_prompts[problem["exam"]]
                        result = run_one(model.litellm_id, problem, registry, system_prompt,
                                         args.max_corrections, run_dir, args.no_vision,
                                         api_key=api_key, prompt_variant=variant)
                    except Exception as e:
                        print(f"  {jee_data.make_qid_slug(problem)}: ERROR — {e}")
                        print(traceback.format_exc())
                        result = None
                    return result, buf.getvalue()
            finally:
                # Rest the KEY, not the worker: holding it across the sleep is
                # what spaces out consecutive calls on one key, which is the
                # granularity every provider's rate limit is enforced at.
                if args.delay:
                    time.sleep(args.delay)
                if pool:
                    pool.release(api_key)

        def _run_batch(indices, run_num):
            run_dir = model_base_dir / f"run_{run_num}"
            run_dir.mkdir(parents=True, exist_ok=True)
            indices = list(indices)
            batch_results, done, total = [], 0, len(indices)
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = {ex.submit(_solve, i, run_dir): i for i in indices}
                for fut in as_completed(futures):
                    result, log = fut.result()
                    done += 1
                    if result is not None:
                        batch_results.append(result)
                    with _print_lock:
                        print(f"[{done}/{total}] {log.rstrip()}", flush=True)
            return batch_results

        for run_num, missing_idx in backfill:
            print(f"\n{'-'*60}\n  BACKFILL RUN {run_num}/{args.num_runs} — {len(missing_idx)} missing — {model.slug}\n{'-'*60}")
            new_results = _run_batch(missing_idx, run_num)
            combined = results_by_run.get(run_num, []) + new_results
            run_stats_by_num[run_num] = jer.aggregate_single_run(combined)
            write_run_summary(model_base_dir / f"run_{run_num}", model.litellm_id,
                              run_num, combined, run_stats_by_num[run_num])
            all_graded_results += combined
            graded = aggregate_graded(combined)
            print(f"\n  Run {run_num} (backfill) — assay final confidence: "
                  f"{run_stats_by_num[run_num].get('assay_final_confidence', 0)*100:.1f}% | ", end="")
            print_graded_summary(f"run_{run_num}", graded)

        forward_range = (range(next_fresh_run, args.num_runs + 1) if next_fresh_run is not None else range(0))
        for run_num in forward_range:
            print(f"\n{'-'*60}\n  RUN {run_num}/{args.num_runs} — {model.slug}\n{'-'*60}")
            run_results = _run_batch(range(len(problems)), run_num)
            run_stats_by_num[run_num] = jer.aggregate_single_run(run_results)
            write_run_summary(model_base_dir / f"run_{run_num}", model.litellm_id,
                              run_num, run_results, run_stats_by_num[run_num])
            all_graded_results += run_results
            graded = aggregate_graded(run_results)
            print(f"\n  Run {run_num} — assay final confidence: "
                  f"{run_stats_by_num[run_num].get('assay_final_confidence', 0)*100:.1f}% | ", end="")
            print_graded_summary(f"run_{run_num}", graded)

        for run_num in results_by_run:
            if not any(run_num == n for n, _ in backfill) and run_num not in run_stats_by_num:
                run_stats_by_num[run_num] = jer.aggregate_single_run(results_by_run[run_num])
                all_graded_results += results_by_run[run_num]

        all_run_stats = [run_stats_by_num[n] for n in sorted(run_stats_by_num)]
        if all_run_stats:
            multi_agg = jer.aggregate_multi_run(all_run_stats)
            jer.print_multi_run_summary(multi_agg, model.slug)
            graded_agg = aggregate_graded(all_graded_results)
            print_graded_summary(f"{model.slug} ALL RUNS", graded_agg)

            agg_path = model_base_dir / "aggregate.json"
            with open(agg_path, "w", encoding="utf-8") as f:
                json.dump({
                    "model": model.slug, "litellm_id": model.litellm_id,
                    "run_tag": run_root.name, "num_runs": args.num_runs,
                    "max_corrections": args.max_corrections,
                    "timestamp": datetime.now().isoformat(),
                    "mathtypes_aggregate": multi_agg,
                    "graded_aggregate": graded_agg,
                    "per_run_stats": all_run_stats,
                }, f, indent=2, default=str)
            print(f"  Aggregate saved to: {agg_path}")

    return skipped

if __name__ == "__main__":
    main()
