# MathTypes v0.2.0 — Progress Review & Roadmap

*Slide-by-slide source material. Slides are separated by `---`. Bracketed bold
notes mark where to drop in a screenshot or figure. Numbers throughout are
pulled live from the actual repo state as of 2026-07-24, not placeholders.*

---

## Slide 1: Title

**MathTypes v0.2.0**
Verifiable, type-checked mathematical reasoning for JEE Advanced

Subtitle: From a SAT pilot to a bounded, enumerable JEE Advanced (Calculus +
Set Theory) type system — data collection, automated annotation, and
evaluation plan.

**[SCREENSHOT: none — title slide]**

---

## Slide 2: Recap — what MathTypes is

- **Types** are categories of mathematical objects/operations (`Derivative(f, x)`,
  `SetIntersection(A, B)`, `Apply(rule: ChainRule, ...)`).
- The **type checker** is a SymPy-backed verifier that confirms whether a
  claimed transformation is actually valid.
- The LLM is forced to express reasoning through these types — every step
  becomes machine-verifiable, not just plausible-sounding.
- Verification feedback closes a **self-correction loop**: wrong steps get
  fed back to the model to retry.
- Positioning: heavier than raw CAS verification (which has no structure),
  lighter than Lean (too heavyweight for this), less noisy than a PRM (which
  is probabilistic, not deterministic).

---

## Slide 3: Why refocus to JEE Advanced (Calculus + Set Theory)

- SAT and MMMU are **saturating** — frontier models already score too high
  for the benchmark to carry much signal about reasoning ceilings.
- A **fixed, bounded syllabus** (JEE Advanced Calculus + Set Theory) is
  enumerable: we can realistically define the full type grammar for it,
  unlike an open-ended "all of math" system.
- Concretely: GPT-5 already scores **90.45%** aggregate on Mathematics across
  2019–2025 JEE Advanced questions (1,460-question run, see Slide 24) — the
  interesting signal is in the residual ~10%, not the aggregate.
- v0.2.0 commits to two licensed practice books as the annotation source
  instead of a generic scraped corpus: **Wiley's Problems in Mathematics for
  JEE** and the **5-book Cengage JEE Advanced series**.

---

## Slide 4: v0.2.0 source corpus — scale

| Book | Pages | Status |
|---|---|---|
| Wiley — Problems in Mathematics for JEE | 740 | Ch. 1 done |
| Cengage — Algebra | 719 | Ch. 1–2 done |
| Cengage — Calculus | 772 | Not started |
| Cengage — Coordinate Geometry | 434 | Not started |
| Cengage — Trigonometry | 390 | Not started |
| Cengage — Vectors and 3D Geometry | 258 | Not started |
| **Total** | **3,313 pages** | |

- Wiley is a pure **vector-text PDF** — math must be rasterized to be
  readable; text extraction mangles it.
- Cengage books are **scanned** — each page is a full embedded JPEG (~1620×2183)
  with an OCR text layer underneath.
- Both are licensed and git-ignored in the repo; only derived crops +
  metadata are meant to be portable artifacts.

---

## Slide 5: The annotation problem this stage solves

- Goal: turn "a solved problem sitting somewhere on a page" into a clean,
  standalone PNG + structured metadata, ready for later MathTypes step-level
  typing.
- Non-trivial because of book layout:
  - 2-column pages.
  - A single solved problem ("Illustration") can span **both columns**, or
    **roll onto the next page**.
- Needed a human-in-the-loop tool: no existing bounding-box/PDF-crop tooling
  existed anywhere in the repo before this stage.

**[SCREENSHOT: a raw 2-column PDF page, e.g. Wiley page 25 or Cengage
Algebra page 310, to show the layout problem before annotation]**

---

## Slide 6: Tool architecture

```
mathtypes_v0.2.0/
├── annotations_tool/
│   ├── app.py        — tkinter GUI: canvas, rubber-band boxing, side panel
│   ├── pdf_render.py  — PyMuPDF (fitz) page rasterizer, 200 DPI, LRU cache
│   ├── assemble.py    — crops bboxes, vertically stacks multi-crop problems
│   ├── storage.py     — JSONL append, resumable state, ID generation
│   ├── books.py        — registry of all 6 source PDFs
│   └── requirements.txt / README.md
└── annotations/        — OUTPUT (git-ignored — derived from licensed PDFs)
    └── <book_key>/
        ├── images/<id>.png
        ├── annotations.jsonl
        └── .state.json
```

- One new dependency: **PyMuPDF (`fitz`)** — renders both the vector-text
  Wiley pages and the scanned Cengage pages through the same code path.
- Everything else (Pillow, tkinter) was already available.

---

## Slide 7: Design decision — rasterize everything, uniformly

- Wiley cannot be read as text (garbled math on extraction) and Cengage is
  already scanned images — so the tool treats **every page as a picture**,
  full stop, at a fixed 200 DPI.
- This means the same crop/stack/save pipeline works identically across a
  740-page vector PDF and a 719-page scanned PDF with zero book-specific
  branching in the annotation logic.
- Trade-off accepted: no OCR/text-layer is used during annotation itself —
  metadata is 100% human-entered at this stage. (OCR/vision transcription
  comes back in the *automation* stage — Slide 20.)

---

## Slide 8: Design decision — multi-crop, multi-page assembly

- A problem's crops accumulate in a list as the annotator navigates pages;
  finishing a problem crops each bbox from its own page render and stacks
  them **vertically, top-to-bottom, in the order added**, onto a white canvas.
- This directly targets the "problem spans two columns or a page break"
  requirement — same UI action (draw box → press **A**) whether the next
  piece is the next column or the next page.

**[SCREENSHOT: a real multi-crop stacked PNG, e.g.
`wiley_objective_ch01_0029` (Illustration 1.14, spans a page break) — show
the two stacked pieces with the white separator between them]**

---

## Slide 9: Design decision — persistent side panel, not a modal

- Chapter and Topic fields **persist** across problems until explicitly
  changed — matches the reality that dozens of consecutive problems share
  the same chapter/topic, so re-typing per problem would be pure friction.
- Problem label and Notes are cleared after each save — they're
  problem-specific, chapter/topic are not.
- Chosen over a "confirm on finish" modal specifically to keep bulk
  annotation fast — this was a deliberate speed-vs-deliberateness trade,
  decided before any annotation began.

**[SCREENSHOT: the app window mid-annotation — canvas with a green
committed box + a red in-progress box, side panel with chapter/topic
filled in, thumbnail strip showing 2 crops]**

---

## Slide 10: Metadata schema

Required: `page`, `book`, `chapter` (persists), `topic`.
Also collected: `question_type`, `has_figure`, `problem_label`, `notes`.
Deliberately **not** collected at this stage: `difficulty` (books don't
self-annotate it, and the annotator isn't positioned to judge it reliably),
`correct_answer` (bootstrapped later, not needed for image extraction).

```json
{
  "schema_version": "0.2.0",
  "id": "wiley_objective_ch01_0001",
  "image_filename": "wiley_objective_ch01_0001.png",
  "image_path": "annotations/wiley_objective/images/wiley_objective_ch01_0001.png",
  "book": "wiley_objective",
  "chapter": "Sets, Relations, and Functions",
  "topic": "Set Theory",
  "problem_label": "Illustration 1.1",
  "question_type": "Subjective",
  "has_figure": false,
  "notes": "",
  "pages": [19],
  "num_crops": 1,
  "crops": [{"page": 19, "bbox_px": [125, 1726, 821, 1880]}],
  "render_dpi": 200,
  "image_size": [696, 154],
  "annotator": "writer.arka@gmail.com",
  "created_at": "2026-07-18T20:22:02+00:00"
}
```

- `pages`/`crops[].page` are 1-indexed PDF page numbers.
- `crops[].bbox_px` + `render_dpi` mean **any PNG can be regenerated from the
  JSONL alone** — the images are a derived cache, not the source of truth.

---

## Slide 11: ID generation — a real design deviation from the original plan

- Original plan: derive the chapter number by parsing it out of the
  `problem_label` text (e.g. "Illustration 1.12" → chapter 1).
- **Actually implemented**: chapter numbers are assigned by **first-seen
  order of the Chapter field text**, tracked in `.state.json`
  (`chapter_order: ["Sets, Relations, and Functions", ...]`).
- Why the change: `problem_label` is free text and not guaranteed to follow
  a consistent "chapter.number" convention (e.g. "Your Turn 1.1", "JEE Main
  1.1" — see Slide 13) — regex-parsing it would be fragile. First-seen-order
  on the Chapter field is robust to any label format.
- IDs look like `wiley_objective_ch01_0001` — book key + chapter number +
  zero-padded running counter, unique per chapter, never reused even if a
  record is later deleted (see Slide 15).

---

## Slide 12: Real progress — headline numbers

| | Wiley — Ch. 1 (Sets, Relations & Functions) | Cengage Algebra — Ch. 1–2 |
|---|---|---|
| Solved problems annotated | **156** | **317** |
| PDF pages touched | 45 (of 740) | 54 (of 719) |
| Multi-crop problems | 58 (37.2%) | 178 (56.2%) |
| Multi-page problems | 22 (14.1%) | 43 (13.6%) |
| Distinct topics tagged | 13 | 25 |

**Total solved problems annotated so far: 473**, across 3 chapters, 2 books.

Cengage Algebra chapters: **Set Theory and Real Number System** (122),
**Theory of Equations** (195).

---

## Slide 13: Real progress — what the data actually looks like

- Question type distribution skews toward worked derivations, not MCQ:
  - Wiley Ch.1: Subjective 96, MCQ-Single 50, MCQ-Multiple 7, Numerical 2, Matching 1.
  - Cengage Ch.1–2: Subjective 288, Numerical 25, MCQ-Single 2, MCQ-Multiple 2.
- `has_figure`: only 3 of 473 problems flagged so far (all in Cengage) — this
  chapter selection is text/algebra-heavy, figures will spike once
  Coordinate Geometry / Vectors is annotated.
- An unplanned-but-useful convention emerged in the Notes field: Wiley tags
  provenance for past-paper-sourced problems, e.g. `problem_label: "JEE Main
  1.1"`, `notes: "JEE Main 2007"` — lets us later distinguish
  textbook-authored illustrations from real past-paper questions embedded in
  the book.

**[SCREENSHOT: `wiley_objective_ch01_0001.png` — Illustration 1.1, a clean
single-crop Subjective problem, used again as the worked example on
Slide 21]**

---

## Slide 14: Real progress — a decision worth discussing: "Your Turn" blocks

- Original plan explicitly said practice blocks ("Your Turn" / "Concept
  Application Exercise") give **answer only, no worked solution** — and
  should be **skipped**.
- Actual annotation included them anyway: **41 of 156** Wiley records
  (26%) are "Your Turn" problems.

**[SCREENSHOT: `wiley_objective_ch01_0002.png` — "Your Turn 1.1": problem
statement + "Ans. 81", no derivation]**

- **Discussion point**: these have no step-by-step solution to type-annotate
  against — they're only usable as **(problem, final answer)** pairs for
  outcome-only supervision or eval, not for MathTypes step verification.
  Worth deciding explicitly: keep collecting them (cheap, useful for a
  separate eval pool) or stop and focus purely on worked Illustrations?

---

## Slide 15: Known issue found during this review — and already fixed

- While pulling stats for this review, one malformed line was found in
  `wiley_objective/annotations.jsonl`: two JSON records concatenated on a
  single line with no separating newline, and record `..._ch01_0027` fully
  missing.
- Root cause is most likely an interrupted/unflushed write (app force-quit
  or crash mid-`append_record`) rather than data actively lost by the
  annotator — `storage.py` writes the PNG before the JSONL line specifically
  to avoid a dangling *image* reference, but a torn *line* write was not
  something the original design accounted for.
- **This has since been manually fixed** — the file now parses cleanly
  (156/156 lines, no duplicate IDs).
- Separately: a handful of ID sequence numbers are missing altogether
  (Wiley: 27, 34, 51; Cengage Ch.1: 62; Cengage Ch.2: 135, 173) — these are
  **benign**: `next_id()` increments and persists the counter before a
  record can be discarded/redone, so a deleted-and-redone problem leaves a
  permanent gap rather than reusing a number. No duplicates were found
  anywhere, which is the real invariant that matters.
- **Open discussion / possible follow-up**: should `storage.py` write
  each JSONL line more defensively (e.g. write-to-temp + atomic rename, or a
  line-level checksum) to make this class of bug impossible rather than just
  unlikely?

---

## Slide 16: Discussion — open questions on the schema so far

1. Keep collecting "Your Turn"/answer-only problems, or restrict to worked
   Illustrations only? (Slide 14)
2. Is `has_figure` granular enough, or should it distinguish "figure is
   essential to solving" vs "figure is decorative/restates the problem"?
3. Should provenance (the "JEE Main 2007" pattern found in Notes, Slide 13)
   become a first-class field instead of freeform notes, now that we know
   it's a real recurring case?
4. Any additional metadata worth capturing now, while a human is already
   looking at each problem, that would be expensive to backfill later?

---

## Slide 17: Part 2 — from v0.1.0's manual pipeline to v0.2.0 at scale

- v0.1.0 (`mathtypes-v0.1.0/`, `mathtypes_version: "0.1.0-alpha"`, scope
  `sat_math_pilot`) already proved the concept: **37 types**, **41 known
  theorems**, **9 categories**, exercised over **35 JEE-Adv-hard** +
  **32 SAT-hard** annotated problems.
- But the type-generation step in v0.1.0 is **entirely manual**:
  a human runs `pipeline.py prompt`, **copy-pastes** the assembled prompt
  into a Gemini chat window, copy-pastes the JSON response back into a file,
  then runs `pipeline.py ingest`.
- At 473 problems already collected (and 3,313 pages of source material
  still ahead), copy-paste-per-problem does not scale. This is the gap v0.2.0
  needs to close.

---

## Slide 18: How the v0.1.0 pipeline actually works today

```
pipeline.py prompt problem.json --out prompt.md   # inject registry+theorems into template
                     ↓  (human copy-pastes into Gemini chat)
pipeline.py ingest gemini_output.json             # validate + save + stage new types/theorems
                     ↓  (human reviews staged proposals)
pipeline.py merge staging/<id>_staged.json --cleanup  # merge into registry.json
```

- `validate_annotation()` checks every step's `type_id` exists (or is
  self-proposed) and that `inputs.keys()` exactly match the type's
  registered signature — this logic is reusable as-is for an automated
  pipeline; it doesn't need to change, just needs to run without a human
  in the middle of every single problem.
- `verify.method` is constrained to **14 fixed dispatch strategies**
  (`check_equivalence`, `sympy_solve`, `sympy_subs_eval`, `dict_match`,
  `theorem_lookup`, `none`, …) — the LLM is not free to invent verification
  logic, only to pick from and parameterize a fixed, auditable set.
  (`verifier.py` itself implements one additional internal dispatch,
  `verify_add_equations`, not currently exposed to the LLM in `prompt.md`.)

---

## Slide 19: Gap analysis — why the registry itself must grow for v0.2.0

- v0.1.0's registry was built for the **SAT pilot scope** — its type list
  is dominated by algebra/calculus/vector operations
  (`solve_linear`, `compute_derivative`, `cross_product`,
  `compute_taylor_series`, `apply_integral_reflection`, …).
- The `categories` list already includes `set_theory` — but **zero** of the
  37 registered types actually belong to it. It's a placeholder category
  with nothing behind it.
- Concretely: **Illustration 1.1** (Slide 13/21) — a basic three-set
  minimum-overlap bound problem — **cannot be typed with any existing
  type or theorem** in the current registry. This is exactly the kind of
  gap the original CLAUDE.md plan anticipated ("enumerable for a fixed
  syllabus") but v0.1.0 never populated, because it was scoped to SAT, not
  JEE Advanced Set Theory.
- This is expected, not a flaw — it's the reason v0.2.0 exists. But it means
  the automated pipeline must be able to **propose and grow new types**,
  not just apply existing ones, especially in its first passes over each
  new chapter.

---

## Slide 20: Automation plan — architecture

```
                 ┌─────────────────────────────────────────────┐
                 │   mathtypes_v0.2.0/annotations/<book>/       │
                 │   images/<id>.png + annotations.jsonl        │  (this stage's output)
                 └───────────────────────┬───────────────────────┘
                                          │  batch runner reads unprocessed records
                                          ▼
      ┌───────────────────────────────────────────────────────────────┐
      │ Step 0 — TRANSCRIBE (vision LLM, API call)                     │
      │   image → clean problem statement + book's own worked solution │
      │   (as text/LaTeX)                                               │
      └───────────────────────────────────┬───────────────────────────┘
                                           ▼
      ┌───────────────────────────────────────────────────────────────┐
      │ Step 1 — TYPE-ANNOTATE (LLM, API call, registry injected)       │
      │   raw solution + current registry.json → solution_steps JSON   │
      │   (reuses prompt.md's schema + rules, unchanged)                │
      └───────────────────────────────────┬───────────────────────────┘
                                           ▼
      ┌───────────────────────────────────────────────────────────────┐
      │ Step 2 — VERIFY (verifier.py, deterministic, no LLM)            │
      │   run each step through its declared verify.method               │
      └──────────────┬───────────────────────────────┬─────────────────┘
                      │ all steps verified            │ some steps failed
                      ▼                                ▼
              save final annotation      ┌─────────────────────────────┐
                                          │ Step 3 — SELF-CORRECT LOOP   │
                                          │  feed back failing step +    │
                                          │  error_detail, ask LLM to     │
                                          │  revise ONLY that step        │
                                          │  (bounded retry budget)       │
                                          └──────────────┬───────────────┘
                                                          │ re-verify (loop to Step 2)
                                                          │ retries exhausted
                                                          ▼
                                              flag for human review
      ┌───────────────────────────────────────────────────────────────┐
      │ Step 4 — new_types / new_theorems → staging/ (unchanged from    │
      │   v0.1.0) → human review → merge into registry.json             │
      └───────────────────────────────────────────────────────────────┘
```

- **Step 0 is new** relative to v0.1.0. v0.1.0 assumed a raw solution
  already existed (from a prior GPT-5.4 solving pass on the question text).
  v0.2.0's images are crops of the **book's own printed solution** — an
  authoritative, human-authored ground truth, not a model's attempt — so it
  must be transcribed off the page first, but it starts from a stronger,
  pre-verified foundation than v0.1.0's model-generated raw solutions did.
- Steps 1–2 reuse v0.1.0's prompt template and `verifier.py` almost
  unchanged — the actual typing rules and verification dispatch don't need
  to be rebuilt, only re-hosted behind an API loop instead of a human
  clipboard.
- Step 3 (self-correction) is the part CLAUDE.md named as the goal from the
  start ("verification feedback creates a self-correction loop") but that
  v0.1.0 never actually implemented — ingestion just recorded `verified:
  null` and stopped.
- Step 4 keeps a **human merge gate** on new types/theorems by default —
  open question below on when/whether to relax that.

---

## Slide 21: Full worked example — Illustration 1.1 end to end

**Input image** (`wiley_objective_ch01_0001.png`, already in hand from
data collection):

> **Illustration 1.1.** In a sports club, 65% of children play football, 70%
> play volleyball and 75% play basketball. What is the smallest percentage
> of children playing all three games?
>
> **Solution:** Out of 100 children, the number who do not play (i) football
> = 35, (ii) volleyball = 30, (iii) basketball = 25. So the maximum number
> who do not play at least one game is 35+30+25=90. Thus the minimum who
> play all three is 100−90=10. **Answer: 10%.**

**[SCREENSHOT: `wiley_objective_ch01_0001.png` again here, side-by-side
with the JSON below, for the "this image becomes this JSON" visual]**

**Step 1 output (type-annotate)** — using only types that already exist in
the v0.1.0 registry (`assign_variable`, `evaluate_expression`) plus one
**proposed new theorem**, since no existing theorem covers a union/complement
bound:

```json
{
  "problem_id": "wiley_objective_ch01_0001",
  "source": "Wiley-Objective",
  "correct_answer": "10",
  "solution_steps": [
    {"step_number": 1, "type_id": "assign_variable",
     "thought": "Complement of football-players, out of 100.",
     "inputs": {"var": "not_football", "expr": "100 - 65"},
     "claimed_result": "not_football = 35", "verified": null, "error_detail": null},
    {"step_number": 2, "type_id": "assign_variable",
     "thought": "Complement of volleyball-players.",
     "inputs": {"var": "not_volleyball", "expr": "100 - 70"},
     "claimed_result": "not_volleyball = 30", "verified": null, "error_detail": null},
    {"step_number": 3, "type_id": "assign_variable",
     "thought": "Complement of basketball-players.",
     "inputs": {"var": "not_basketball", "expr": "100 - 75"},
     "claimed_result": "not_basketball = 25", "verified": null, "error_detail": null},
    {"step_number": 4, "type_id": "apply_theorem",
     "thought": "Bound the number missing at least one game by the union bound on the three complements (Boole's inequality) — this is the step with no existing type.",
     "inputs": {"theorem": "boole_inequality_union_bound",
                "events": "[not_football, not_volleyball, not_basketball]"},
     "claimed_result": "max_missing_at_least_one = 90", "verified": null, "error_detail": null},
    {"step_number": 5, "type_id": "evaluate_expression",
     "thought": "Minimum playing all three is the complement of the bound above.",
     "inputs": {"expr": "100 - 90"},
     "claimed_result": "10", "verified": null, "error_detail": null}
  ],
  "summary": {"total_steps": 5, "type_coverage": 1.0,
              "types_used": ["assign_variable","assign_variable","assign_variable","apply_theorem","evaluate_expression"],
              "unique_types_used": 3, "new_types_introduced": ["boole_inequality_union_bound (theorem)"]},
  "new_types": [],
  "new_theorems": [
    {"theorem_id": "boole_inequality_union_bound", "domain": "set_theory",
     "conditions": "A_1..A_n are subsets of a finite universal set of size N",
     "conclusion": "|A_1 ∪ ... ∪ A_n| <= sum(|A_i|), with equality iff the A_i are pairwise disjoint",
     "verification": "numerically sample: assert sum(complement_sizes) >= union_size for random valid instances; check claimed bound equals min(sum(complement_sizes), N)"}
  ]
}
```

**Step 2 (verify)**: steps 1, 2, 3, 5 all hit `sympy_subs_eval`/
`check_equivalence` and pass trivially (pure arithmetic). Step 4 hits
`theorem_lookup` — but `boole_inequality_union_bound` isn't in the registry
yet, so it's flagged, **not failed**: this is a staging case, not a
self-correction case (the step is mathematically fine, the registry is
just missing the theorem it needs).

**Step 4 (staging → merge)**: `boole_inequality_union_bound` gets staged,
a human reviews the theorem definition once, and merges it. **Every future
JEE Advanced set-cover / minimum-overlap problem across all 3,313 remaining
pages can now reuse it for free.**

---

## Slide 22: Automation — design decisions to make explicitly

1. **Which model(s) for which step?** Transcription (Step 0) is a vision
   task; type-annotation (Step 1) is a structured-reasoning task. They don't
   have to be the same model — v0.1.0's workflow already used two models
   this way (GPT-5.4 solving, Gemini typing).
2. **API layer**: `eval/` already standardizes on `litellm` for
   model-agnostic calls — the automation runner should reuse that rather
   than introduce a second calling convention.
3. **Retry budget for the self-correction loop**: how many re-attempts per
   failing step before giving up and flagging for human review? (v0.1.0 had
   no loop at all, so there's no existing number to inherit.)
4. **New-type/theorem merge gate**: stay human-reviewed for every proposal
   (current v0.1.0 default), or auto-merge once a category has enough
   precedent (`--auto-merge` flag already exists in `pipeline.py`, just
   unused so far)? Risk of auto-merge: registry drift/duplication if the
   LLM proposes near-duplicate types under different names.
5. **Batch size / cost**: 473 problems today, thousands more once all 6
   books are covered — worth costing out a full pass (2 API calls per
   problem, plus retries) before committing to a cadence.

---

## Slide 23: Part 3 — the evaluation set

- Existing hard-subset methodology (already run): sample JEE Advanced
  questions across many LLM attempts, keep the ones models get wrong.
  `datasets/jee_hard_questions_math.csv` = **35 questions**, spanning
  2019–2025 (2019: 4, 2021: 3, 2022: 7, 2023: 11, 2024: 2, 2025: 8).
- This is the same "hardest subset first" strategy CLAUDE.md proposed as an
  alternative/complement to syllabus-first type generation — and it's
  already operational, not hypothetical.

---

## Slide 24: Current model baseline (why the hard subset matters)

From the existing GPT-5 evaluation run (1,460 questions, all subjects, 2019–2025):

| Breakdown | Accuracy |
|---|---|
| **Overall** | 84.93% |
| Mathematics only | **90.45%** (445/492) |
| Numerical questions | 81.44% (531/652) — the weakest question type |
| 2025 (most recent year) | 79.47% — the weakest year |

- The aggregate is high enough that undifferentiated JEE Advanced math is
  losing signal — consistent with the SAT/MMMU saturation argument from
  Slide 3. The **hard subset (the ~10% GPT-5 gets wrong) is where a
  verifiable, type-checked reasoning trace should show the clearest gain**.

---

## Slide 25: NEW — 2026 JEE Advanced as a contamination-free held-out set

- The multilingual JEE dataset has just been extended with **2026** papers:
  **102 questions total**, **34 Mathematics-only** (P1: 16, P2: 18; MCQ-Single
  8, MCQ-Multiple 9, Numerical 13, Matching 4).
- These questions were not run through the hard-subset sampling process yet
  — no model has been evaluated against them as of this review.
- **Why this matters**: 2026 JEE Advanced postdates the training cutoff of
  essentially every current frontier model. It is very unlikely to be
  contaminated in pretraining data, unlike 2019–2025 questions which have
  had years to circulate online and potentially leak into training sets.
- Proposed use: run the **same multi-attempt hard-subset sampling** on these
  34 questions once enough models are available, to get a clean, unleaked
  "hard subset v2" — then this becomes the primary benchmark for measuring
  whether the MathTypes self-correction loop (Slide 20) produces a real
  accuracy gain, not just an artifact of memorized past-paper questions.

---

## Slide 26: Proposed evaluation protocol

1. Baseline: run current frontier model(s) on the 2026 math questions
   (34 total) cold, no MathTypes scaffolding — establish the ceiling problem
   is still real on unleaked data.
2. Identify the 2026 hard subset the same way the 2019–2025 one was built
   (multiple attempts, keep consistent failures).
3. Re-run the same hard questions **with** the MathTypes type-checked
   reasoning scaffold + self-correction loop (Slide 20) active.
4. Compare accuracy, and — as important as accuracy — compare **how many
   steps were verifiably correct**, not just whether the final numeric
   answer matched. A model can get the right answer with wrong reasoning;
   MathTypes is specifically meant to catch that.

---

## Slide 27: Status summary / what to decide today

**Done:**
- Annotation tool built, tested, in active use (473 problems collected).
- v0.1.0 manual pipeline (registry, prompt template, validator, verifier)
  already proven on 67 problems (35 JEE-Adv-hard + 32 SAT-hard).
- 2026 held-out eval data identified and quantified.

**Needs a decision:**
- Schema questions from Slide 16 (Your Turn inclusion, `has_figure`
  granularity, provenance field).
- Storage robustness follow-up from Slide 15 (atomic JSONL writes).
- Automation design decisions from Slide 22 (models per step, retry budget,
  merge-gate policy, cost/cadence).
- Evaluation protocol from Slide 26 — confirm this is the right shape before
  building the runner.

**Proposed next steps:**
- Continue annotation (next: finish Wiley, or move to Cengage Calculus —
  whichever better feeds the automation pilot).
- Build the Step 0–4 automation runner (Slide 20) as a pilot on the 473
  problems already collected, since they need no further data work.
- Stand up the 2026 hard-subset sampling run in parallel (independent of the
  annotation track, can start immediately).
