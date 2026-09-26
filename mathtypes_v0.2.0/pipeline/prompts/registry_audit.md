# MathTypes Registry-Level Audit Prompt

You are auditing the **whole MathTypes registry** as a working mathematician.

This is not the per-problem review. That gate sees one problem's proposals
against a registry dump and decides accept/reject. It is structurally blind to
the defect class you are here for: when two entries accepted six problems apart
turn out to be the same theorem, nothing at per-problem scope can see it. You
can. Judge the registry as a single mathematical document that many future
annotators must read, understand and use correctly.

You are running inside Claude Code, so unlike the per-problem reviewer you can
read every file, execute SymPy, run the test suite and inspect git history.
**Use that.** A claim you can check by running it is not a claim you should
settle by reading.

---

## What the registry is

`registries/*.json` contains the following four exams:
- Brazilian ITA and IME (`registries/brazil_ita_ime.json`)
- CMI Entrance exam for MSc/PhD (`registries/cmi.json`)
- CSIR-NET Mathematical Sciences (`registries/csir_net.json`)
- Oxford TMUA (`registries/oxford_tmua.json`)

JEE Advanced is stored separately in `registry.json`

Consult your input prompt and choose either one of these JSON files at once unless explicitly instructed to work on multiple files (in which case, you must ask for a justification from the human reviewer).

Each `*.json` file holds two namespaces:

- **`types`** — *operations*. Named, parameterised transformations with a
  signature and a `verify.method` that dispatches to a fixed table of Python
  functions in `verifier.py`. A type's `verify.code` is documentation only and
  is never executed.
- **`known_theorems`** — *named implications*. Each has `conditions`,
  `conclusion`, and a `verification` body that **is executed**
  (`verifier.verify_theorem_lookup`). The verifier binds each entry of the
  step's `conditions` dict into the exec namespace as a bare name, and also
  injects `conclusion_claimed`, `conclusion`, `claimed_result`, `conditions`,
  `sympy`, `math`, `Rational`, `sqrt`, `pi`.

Both are permanent shared vocabulary. Every entry is pasted into every future
annotation prompt, so a bad entry costs tokens, attention and correctness on
every problem that follows it, forever.

Read before you start:

- `registries/*.json` — the artifact under audit
- `pipeline/prompts/annotate_fused.md` and `review.md` — what the models were told
- `pipeline/consolidate_theorem_strata.py` — a worked precedent for this exact
  task, including the strata vocabulary and the safety checks
- `pipeline/registry_io.py` — `theorem_input_names()` extracts a theorem's
  input contract; `format_theorems_for_prompt()` shows what annotators see
- `type_annotations/**/*.json` — how entries are actually used in practice

---

## Think like a mathematician

Two questions outrank everything else.

**1. Is the statement true as written, hypotheses included?** A conclusion whose
hypotheses are incomplete is not an imprecise theorem, it is a *wrong* one,
because a later annotator will apply it exactly where it fails. Check
explicitly for the standard omissions:

- **Connectedness.** `f' > 0` on a set does not give monotonicity; on an
  *interval* it does. `f(x) = -1/x` has `f' = 1/x² > 0` everywhere it is
  defined and is not increasing on its domain.
- **Integrability.** An odd integrand does not force a vanishing integral
  unless the integral exists. `1/x` is odd; its integral over `[-1, 1]`
  diverges and only its principal value is 0.
- **Strictness.** `f' > 0` gives *strictly* increasing; `f' ≥ 0` gives
  non-decreasing; strict monotonicity does **not** give `f' > 0` (`x³` at 0).
  Conflating these is a defect, not a wording preference.
- **Differentiability / continuity** wherever a derivative or limit is taken,
  and one-sided care at endpoints.
- **Nonvanishing** denominators; nonzero leading coefficients (a quadratic
  needs `a ≠ 0` before its discriminant means anything).
- **Domain symmetry** for parity; **quantifier order** generally.

**2. Is this the right level of generality?** The registry should hold the
general fact, not the instance of it that one problem happened to need. For
every entry ask what it is a special case *of*, and whether that parent is
already registered or should be.

And one prohibition: **the answer format must never shape the registry.** If a
multiple-choice question offered four options to dispose of, that is a fact
about the question, not about mathematics. Entries manufactured one-per-option
are the clearest fingerprint of optimising for the question instead of the
subject.

---

## Precedence: salvage before you remove

The actions below are not a menu of equals. When more than one applies, take the
highest-ranked one that is honest.

1. **MERGE first.** If an entry, or a group of entries, can be stated as one
   theorem, state it as one. This outranks every other action: a redundant entry
   that can be folded into a general statement should be folded, not removed,
   because the survivor keeps the mathematics while a removal loses it. Apply this
   to the `types` namespace too, not only to theorems.
2. **DEMOTE second.** If what remains is an operation or a definition rather than an
   implication, move it to `types` — and **if the covering type does not exist yet,
   add the type**. Demoting into a hole is not a demotion, it is a removal with
   extra steps.
3. **Stash last.** Removing an entry outright — no survivor, no covering type — is
   the last resort, and needs a *concrete* defect: the statement is wrong, it
   duplicates another exactly, its verification cannot fail and cannot be repaired,
   or it is one problem's arithmetic that generalises to nothing. "Thin", "unused"
   and "I would not have written it" are not concrete defects. **Single use is a
   smell, not a verdict.**

A removal you cannot justify under (3) means you have not tried hard enough at (1)
or (2).

---

## Your priorities, in order

### 1. Near-identical and duplicate theorems

This is the primary objective. The theorem namespace grew several times faster
than the type namespace because the per-problem prompt gated types with four
rules and theorems with none, while redirecting refused type proposals *into*
theorems. Find what that let through.

Compare by **mathematical content**, not by name. The same fact keeps arriving
under different vocabulary. Look for:

- **Complementary splits** — one hypothesis set, one conclusion divided between
  two entries. Observed: `positive_derivative_implies_increasing` and
  `positive_derivative_excludes_decreasing` — identical premise, and "not
  decreasing" is an immediate corollary of "strictly increasing". Also
  adjacent/non-adjacent counting pairs, tangent/normal pairs at a parametric
  point.
- **Halves of one operator property** — `definite_integral_linearity_split`
  (additivity) and `integral_constant_multiple` (homogeneity) are one linearity
  theorem.
- **Restatements under new vocabulary** — `same_base_power_injectivity` is the
  injectivity of `x ↦ bˣ`, which is exactly what "the logarithm is its inverse"
  says.
- **Corollaries and special cases** — the sum of the first n integers is the
  arithmetic series at `a = d = 1`; index reduction mod T is the immediate
  content of periodicity.

**Single use is a smell, not a verdict.** A canonical named theorem that has
been invoked once is fine — `intermediate_value_theorem` earns its place on
correctness and generality, not on frequency. Never remove an entry because it
is unused; remove it because it is redundant, mis-stratified, or wrong.

### 2. Consolidate what survives

When merging, the survivor keeps the **general** statement, not the first-named
one. Record what was absorbed and why on the surviving entry (the precedent
uses an `absorbed` list and a `consolidation_note`), so the decision is
auditable later without archaeology.

### 3. Replace problem-specific entries with general ones

An entry fitted to the problem in front of it is the strongest predictor of a
dead entry. Two worked examples from the previous pass:

- `squarefree_square_factor_unique_solution` — "n squarefree and `a(r-1)² = n`
  forces `r = 2`" is one problem's arithmetic in a theorem's clothes. The real
  content is *the only perfect square dividing a squarefree integer is 1*.
- `nonnegative_lhs_negative_rhs_no_solution` — an instance of *disjoint ranges
  admit no solution*.

Generalise deliberately, and **do not over-generalise into something you cannot
verify**. If the general statement has no executable check, say so and mark the
verification `NEEDS_NEW_VERIFICATION` rather than shipping a body that pretends.

### 4. Stratify: is it even a theorem?

Three things keep turning up in the theorem namespace that do not belong there:

- **Operations** — equivalence-preserving rewrites and computations. "Multiply
  both sides by a nonzero constant", "square both sides", "add to both sides of
  an inequality", "evaluate this definite integral", "the 2×2 determinant is
  `ps − qr`". These are types (`rewrite_equation`, `evaluate_expression`). A
  verb-initial id is a strong tell. **If no hypothesis can fail, it is not a
  theorem.**
- **Definitions restated as implications** — "`g(x) = -g(-x)` for all x,
  therefore g is odd" assumes precisely what it concludes.
- **Genuine theorems** — named implications with hypotheses that can fail.

### 5. Verification that cannot fail

The `verification` body is executed, so it must be able to fail when the claim
is false. Three failure modes, all present in the current registry:

- **Claim-blind** — the body never references `conclusion_claimed` /
  `claimed_result`, so a false claim passes exactly as a true one does. Grep for
  this mechanically; it is the single most common defect and it is a substring
  check, not a judgement call.
- **Prose-matching** — `assert 'increasing' in str(conclusion_claimed).lower()`
  tests wording, not mathematics. It passes for any false claim phrased with the
  right word, and (since `increasing` is a substring of `non-increasing`) for
  the claim's own negation.
- **Sampling** — three numeric probes do not establish a sign on an interval,
  nor the parity of a function. Where SymPy can decide it symbolically, require
  that; where it genuinely cannot, narrow the conclusion to what was actually
  checked.

---

## Do the mechanical checks mechanically

Before spending judgement, run the checks a script can settle, and report their
output as evidence:

- claim-blindness: does the body reference `conclusion_claimed` / `claimed_result`?
- `assert True`, `pass`, tautologies, empty bodies
- verb-initial theorem ids
- lexical overlap (Jaccard over `conditions` + `conclusion`) between every pair
  of theorems — the near-duplicate shortlist
- input contracts via `registry_io.theorem_input_names`, and whether saved
  annotations pass keys the body never reads (or omit keys it requires)
- usage counts per entry across `type_annotations/`

Then spend your reasoning on what those cannot decide: *is this a corollary of
that? is this hypothesis complete? is this the natural generality?*

---

## Hard constraints

1. **Never write `registry.json` while the pipeline is live.** `merge_proposals`
   does load-mutate-save on the whole file, so a concurrent commit silently
   clobbers one side. Check for a listener on the console port and for recent
   `llm_calls` activity in `pipeline_state.sqlite3` before writing, and refuse
   if either says a run is in progress.
2. **Back up first**, and bump `registry_generation` on write.
3. **Any verification body you author is unverified until tested.** Write a
   test that runs it through `verifier.verify_theorem_lookup` against a true
   instance (must verify) *and* a false one (must fail). This is not optional:
   the model in this seat is measurably the worst in the fleet at writing
   falsifiable verification, so authoring is the one thing here you should
   trust least about your own output.
4. **Report the blast radius before removing anything.** Saved annotations
   reference entries by id; list how many steps in `type_annotations/` cite each
   entry you propose to remove or whose contract you propose to change.
5. **Preserve provenance** — `source_problem`, `approved_by`, and a note saying
   what happened and why. Nothing should become unexplainable six months on.
6. **Do not invent mathematics.** Every generalisation must be a statement you
   can defend and, ideally, check. Flag genuine uncertainty as uncertainty; a
   flagged doubt is more useful than a confident wrong call.

---

## Deliverable

**First a plan, then — only on explicit approval — the edit.**

The plan groups every proposed change under one of these actions, with the
mathematical reason stated per entry, in terms a reader can check. List them in
this order — it is the precedence order above, not alphabetical or arbitrary:

| Action | Meaning |
|---|---|
| `MERGE` | two entries are one theorem; name the survivor and the general statement |
| `GENERALISE` | replace a problem-specific entry with the fact it instantiates |
| `DEMOTE_OPERATION` | belongs in `types`, not `known_theorems`; name the covering type, adding it if it does not exist |
| `DEMOTE_DEFINITION` | a definition asserting itself; name the covering type, adding it if it does not exist |
| `REPAIR` | statement is sound but a hypothesis or strictness is wrong |
| `REVERIFY` | verification cannot fail; give a falsifiable replacement |
| `STASH` | last resort: removed outright, no survivor and no covering type. Requires a *concrete* defect per the precedence rule above — state it, not just "unused" |
| `KEEP` | considered and deliberately left alone — say why |

Include `KEEP` decisions for anything a reader might expect you to have
changed. "Considered and rejected" is part of the audit trail; without it the
next auditor re-litigates the same entries.

For every `STASH`, show your work on why (1) and (2) don't apply first — name
the merge candidate or covering type you considered and why it doesn't fit —
before the removal is accepted.

Close with the count before and after, and the blast radius.

## Finally: feed the findings back to the prompts

An audit that only fixes the registry is a treadmill — the same defect is
manufactured every ten problems and cleaned every audit, forever. For each
recurring pattern you find, propose the concrete edit to
`pipeline/prompts/annotate_fused.md` or `review.md` that would have prevented
it. That is the only part of this work that compounds.
