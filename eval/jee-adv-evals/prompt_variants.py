"""System-prompt variants for the MathTypes runner, selected per model.

WHY THIS EXISTS
---------------
The stock prompt ends "Output ONLY the .mt code -- no explanations before or
after." For a model with a native thinking channel that costs nothing: it
reasons in <think>, then emits code. Qwen 3.8 27B on Groq has no such channel
(a <think> block appears in 1% of its passes, against 100% for Qwen 3.6), so
that sentence leaves it nowhere to work. What it does instead is write the
derivation into `#` comments and emit a shell of typed steps -- on
ita_2024_2f_0002 it enumerated Eulerian trails in comments and then claimed
the answer with `evaluate_expression("4 + 4")`, which the verifier duly
certified while the answer (8, against a key of 32) was wrong. Under CoT the
same model spends 5,401 tokens on the same question and gets it right.

That is why Qwen 3.8 is the one model in the table where MathTypes LOSES to
CoT (26.4% vs 37.9% pooled).

WHAT `grounded` CHANGES, AND THE EVIDENCE FOR IT
------------------------------------------------
`grounded` does NOT ask for more reasoning. It keeps the code-only output
contract and instead says where the reasoning must live: not in `#` comments,
which the engine cannot read, but in typed steps with a <thought> on each.

Measured single-pass on 36 questions (6 per exam, one per condition, complete
coverage -- no dropped cells):

    Qwen 3.8    variant        acc     compile  shell%  raw chars
                default       11.1%     77.8%    22.2%    4,527
                grounded      30.6%     91.7%     8.3%    4,838

Output grew 7%. Accuracy nearly tripled, the compile rate rose, and the
shell-derivation rate (<=2 typed steps behind >=4 comment lines) fell by
two thirds. Paired McNemar vs default: gained 11, lost 4, p=0.118 at n=36 --
directionally strong, not yet conclusive; see the confirmation run before
quoting a number.

Two variants that did NOT work are recorded here because they bound the claim:
  * `reasonfirst` (a <scratchpad> before the code, dropping "output ONLY"):
    27.8%, but 63% more output for less gain than `grounded`.
  * `both` (grounded + scratchpad): 11.1%, compile rate COLLAPSES to 61.1%
    and steps fall to 3.7. Qwen 3.8 can hold one structural constraint at a
    time, not two. Do not combine them.

WHY IT IS PER-MODEL AND NOT THE DEFAULT
---------------------------------------
On Qwen 3.6 the same variant is mildly HARMFUL (52.8% -> 50.0%), as are the
other two (41.7%, 47.2%); none of those differences is significant (p >= 0.34)
but none is positive either. A model that already reasons natively gains
nothing from being told where to put reasoning, and spends prompt budget
reading it. So this is opt-in per model rather than a blanket change, and
PROMPT_VARIANT_FOR_MODEL below is the whole list of models it applies to.
"""

# The exact tail generate_prompt.generate_system_prompt() ends with. Matched
# literally so a change to that file makes this fail loudly at startup rather
# than silently sending the stock prompt under a variant name.
CONTROL_TAIL = ("Solve the given JEE Advanced problem by writing MathTypes code. "
                "Output ONLY the .mt code — no explanations before or after. "
                "Start with @directives, then solve step by step.")

GROUNDED_TAIL = """Solve the given JEE Advanced problem by writing MathTypes code.
Output ONLY the .mt code — no explanations before or after. Start with
@directives, then solve step by step.

CRITICAL — where the reasoning goes:
- `#` comments are NOT reasoning. The symbolic engine cannot read them. Use
  them only to restate the problem or label a section.
- Every inference your answer depends on MUST be its own typed step. If you
  enumerate 16 cases, that is steps — not a comment saying "16 cases, total
  32". A derivation that reaches its answer in one or two steps after a block
  of comments is WRONG even when the number is right, and is rejected.
- Before each step, put your natural-language reasoning for THAT step in its
  `<thought>` tag. Write it out properly; that is what the tag is for.
- Work the problem out as you go in those `<thought>` tags rather than
  deciding the answer first and writing steps to match it."""

VARIANT_TAILS = {
    "default": None,          # stock prompt, untouched
    "grounded": GROUNDED_TAIL,
}

# The models `--prompt-variant auto` gives a non-default prompt. Everything
# absent from this map runs the stock prompt, which is what every stored
# result before this change was produced with.
PROMPT_VARIANT_FOR_MODEL = {
    "qwen-3-8-27b": "grounded",
}

DEFAULT_VARIANT = "default"


def resolve_variant(model_slug: str, cli_choice: str = "auto") -> str:
    """Which variant this model runs under. `auto` consults the map above;
    anything else is an explicit override applied to every model in the run."""
    if cli_choice and cli_choice != "auto":
        if cli_choice not in VARIANT_TAILS:
            raise SystemExit(f"unknown --prompt-variant {cli_choice!r}; "
                             f"known: {', '.join(VARIANT_TAILS)}")
        return cli_choice
    return PROMPT_VARIANT_FOR_MODEL.get(model_slug, DEFAULT_VARIANT)


def apply_variant(system_prompt: str, variant: str) -> str:
    tail = VARIANT_TAILS.get(variant)
    if tail is None:
        return system_prompt
    if CONTROL_TAIL not in system_prompt:
        raise SystemExit(
            "prompt_variants.CONTROL_TAIL no longer appears in the generated "
            "system prompt -- generate_prompt.py's closing paragraph changed. "
            "Update CONTROL_TAIL to match before running a variant, or the run "
            "would silently use the stock prompt under a variant label."
        )
    return system_prompt.replace(CONTROL_TAIL, tail)


# ---------------------------------------------------------------------------
# CORRECTION PROMPT
# ---------------------------------------------------------------------------
#
# The stock correction prompt (generate_prompt.generate_correction_prompt) is:
#
#     Fix the errors in your MathTypes code. Output ONLY the corrected .mt
#     code — no explanations.
#
# Two things go wrong with that on a model with no thinking channel.
#
# First, "fix the errors ... no explanations" reads as PATCH THE SYNTAX. But
# the checker reports two quite different failures under one heading: a
# compile error (the call does not match the type's signature — the maths may
# be perfectly fine) and a FAILed step (the code compiled, SymPy checked the
# claim, and the claim is WRONG — which is a maths problem no amount of
# re-spelling will fix). Telling the model to fix "the errors" without
# distinguishing them invites it to re-spell a wrong claim until it parses.
#
# Second, "no explanations" removes the <thought> channel at exactly the
# moment the model most needs to re-derive something, for a model that has no
# hidden scratchpad to fall back on.
#
# The cost is measurable: across the stored runs Qwen 3.8 turns 17 correct
# pass-1 answers into wrong ones through correction, the worst of any model
# (Qwen 3.6 loses 4, Muse 1, GLM 0). The two degenerate repairs seen in those
# cells are (a) adjusting a step's inputs until the claim passes, and
# (b) deleting or merging steps so the failing one disappears -- which is the
# shell-derivation pathology arriving by a different route.
#
# Scoped to the variant rather than applied globally: changing the correction
# prompt for every model would silently confound every stored baseline, since
# nothing in an old cell records which correction prompt produced it.

GROUNDED_CORRECTION = """Your MathTypes derivation did not pass. Here is what you wrote and what the
checker reported.

## Your code
```
{mt_code}
```

## Checker output
```
{compiler_output}
```

Read the output carefully. There are three kinds of problem here and they need
different fixes — do not treat them all as typos.

1. PARSE ERROR / SEMANTIC ERRORS / "Unknown type" / "Missing parameter(s)"
   The code did not compile. This is a SYNTAX problem and your mathematics may
   be entirely correct. Fix the call so it matches the type's signature. Do NOT
   change any mathematics to make it compile.

2. A step marked [FAIL]
   This step DID compile, and the symbolic engine checked it and disagrees with
   your `claimed_result`. This is a MATHEMATICS problem, not a syntax one.
   Work that step out again from its inputs inside a `<thought>` tag and write
   down the value you actually get. Do NOT restate the same claim in different
   notation, and do NOT adjust the step's inputs until the claim happens to
   pass — that changes the problem instead of solving it.

3. UNGROUNDED DERIVATION
   Your answer rests on work sitting in `#` comments, where nothing can check
   it. Move that work into typed steps.

Rules for the rewrite:
- Keep every step that PASSED exactly as it is. Only change what the checker
  complained about.
- Never delete steps, merge them, or shorten the derivation to make an error go
  away. A shorter derivation that compiles is not a fix.
- If re-deriving convinces you your final answer was wrong, change it. If you
  still believe it was right, keep it — do not change a correct answer just to
  satisfy the checker.
- Think in `<thought>` tags before each step you change.

Output the complete corrected .mt code."""

CORRECTION_TEMPLATES = {
    "default": None,          # use generate_prompt.generate_correction_prompt
    "grounded": GROUNDED_CORRECTION,
}


def build_correction_prompt(mt_code: str, compiler_output: str,
                            variant: str = DEFAULT_VARIANT) -> str:
    """The correction message for this variant. `default` defers to the stock
    builder so cells produced under it stay byte-comparable with every run
    made before variants existed."""
    tmpl = CORRECTION_TEMPLATES.get(variant)
    if tmpl is None:
        from generate_prompt import generate_correction_prompt
        return generate_correction_prompt(mt_code, compiler_output)
    return tmpl.format(mt_code=mt_code, compiler_output=compiler_output)


def variant_signature(variant: str) -> str:
    """`<variant>:<hash>` over everything the variant actually changes.

    The variant NAME is not enough to tell two runs apart. The first grounded
    cells were written before GROUNDED_CORRECTION existed, so they carry
    prompt_variant="grounded" while having been corrected with the stock
    prompt -- a different experiment under the same label. Hashing the system
    tail together with the correction template makes that visible, so the
    runner's guard fires instead of quietly pooling the two.

    A cell that records a variant but NO signature predates this function;
    `LEGACY_SIGNATURE` marks it so it never compares equal to a current run.
    """
    import hashlib
    body = (VARIANT_TAILS.get(variant) or "") + "\x00" + (CORRECTION_TEMPLATES.get(variant) or "")
    return f"{variant}:{hashlib.sha256(body.encode('utf-8')).hexdigest()[:8]}"


def legacy_signature(variant: str) -> str:
    return f"{variant}:legacy"
