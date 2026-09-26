# Audit-effectiveness ablation — registries

Three JEE Advanced registries, all on the same exam and the same evaluation
rows, so the comparison is paired on `(model, uid)`.

| file | types | theorems | generation | eval-sourced entries | what it is |
|---|---|---|---|---|---|
| `jee_preaudit_37T48Th.json` | 37 | 48 | (pre-v0.2.0) | **52** | the registry `mt-hardset-pp` actually ran against (git `85df51c85`, snapshot dated 2026-09-01) |
| `jee_preconsolidation_22T93Th.json` | 22 | 93 | 63 | 0 | 2026-09-15, after the type audits and after quarantine, before theorem consolidation (`registry.json.bak.1789553714`) |
| *(none — use `mathtypes_v0.2.0/registry.json`)* | 24 | 75 | 66 | 0 | the shipped registry; already run as `mt-audited-jee-22T75Th` |

## Why three and not two

The two-arm version of this ablation (pre-audit vs post-audit) moves more than
one variable, and on JEE Advanced it moves three:

1. **The per-exam registry split.** Stated in `paper/ablations/README.md` as the
   confound. It does not apply here: `mt-hardset-pp` ran every exam against
   `registry.json`, and `registry.json` *is* the JEE registry, so for JEE rows
   specifically the split changed nothing. Restricting this ablation to JEE
   Advanced removes that confound outright — which is the main reason to run it
   on one exam rather than six.

2. **Eval-set decontamination.** This one is real and large. The 2026-09-01
   registry carries **52 entries whose `source_problem` is an evaluation
   problem** — the 52 that `pipeline/quarantine_eval_sourced.py` later removed.
   So the pre-audit arm was scored against vocabulary induced from the very
   problems it was solving. Any pre→post difference therefore includes losing
   that advantage, and the direction matters: contamination should *help* the
   pre-audit arm, so a positive audit effect measured this way is a lower
   bound, not an inflated one.

3. **The audit itself** — 37 types down to 22 by generalisation, then 93
   theorems down to 75 by consolidation.

`jee_preconsolidation_22T93Th.json` exists to separate (3) from (2). It is
post-quarantine (0 eval-sourced entries), post-type-audit, and pre-theorem-
consolidation, so **pre-consolidation → shipped is an audit measurement with no
contamination difference and no split difference in it.** It is not perfectly
single-variable: the shipped registry is three generations later (63 → 66) and
gained two types (`extract_series_coefficient`, `compare_series_coefficients`)
as well as losing 18 theorems. Report it as "theorem consolidation plus three
generations of ordinary induction", which is still a much narrower claim than
the two-arm version supports.

## Regenerating

```
git show 85df51c85:mathtypes_v0.2.0/registry.json \
  > mathtypes_v0.2.0/registries/ablation_audit/jee_preaudit_37T48Th.json
cp mathtypes_v0.2.0/registry.json.bak.1789553714 \
  mathtypes_v0.2.0/registries/ablation_audit/jee_preconsolidation_22T93Th.json
```

Both are verbatim historical snapshots. Do not edit them; if one needs to
change, the ablation needs re-running.
