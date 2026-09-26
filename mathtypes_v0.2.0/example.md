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

## Full worked example Illustration 1.1 end to end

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