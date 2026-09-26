"""Remove vocabulary policing from theorem verifications that mistook it for
verification.

Nine registry theorems gate their conclusion on an English word appearing in
`conclusion_claimed`. That check fails in both directions: it passes a false
claim worded correctly, and it REJECTS a true claim stated formally. The second
half cost a real problem — train_jee_adv_2012_p2_0016 applied the Intermediate
Value Theorem to 2x^3 - 10x^2 + 14x - 5 on [0, 1] with f(0) = -5 and f(1) = 1,
which is correct, and burned all five correction attempts because it wrote the
conclusion as the equation `2*x**3 - 10*x**2 + 14*x - 5 = 0` rather than the
prose word "root".

The distinction that matters is whether the word DISCRIMINATES:

  KEEP   'min' vs 'max', 'increasing' vs 'decreasing', 'invertible' vs
         'singular', 'overestimate' vs 'underestimate'. Here the word is the
         only thing separating the theorem's true conclusion from its
         opposite, so checking it is genuine verification.

  RELAX  'root'/'solution', 'tangency', 'periodicity', 'six triangles'. These
         demand a vocabulary without distinguishing anything — the surrounding
         asserts already did the mathematics. Requiring them only rejects
         annotations that were more formal than the entry expected.

Relaxed entries keep a CONTRADICTION guard, which is the half that carries
information: a claim that explicitly denies the conclusion still fails.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import config  # noqa: E402

# theorem_id -> (old assertion line fragment, replacement block)
RELAX: dict[str, tuple[str, str]] = {
    "intermediate_value_theorem": (
        "assert 'root' in c or 'solution' in c or 'zero' in c",
        """states_root = ('root' in c or 'solution' in c or 'zero' in c)
if not states_root:
    # A formal claim — `f(x) = 0` — states existence of a root exactly as the
    # prose does, and is the better annotation. Check it mathematically
    # instead of demanding the English word.
    try:
        _s = str(conclusion_claimed).replace('^', '**')
        _l, _sep, _r = _s.partition('=')
        _d = sympy.sympify(_l) - (sympy.sympify(_r) if _sep else 0)
        states_root = (sympy.simplify(_d - g) == 0) or (sympy.simplify(_d + g) == 0)
    except Exception:
        states_root = False
assert states_root, 'conclusion must state that f = 0 has a solution in the interval'"""),

    "line_circle_tangency_distance_criterion": (
        "assert 'tangent' in str(conclusion_claimed).lower()",
        """c = str(conclusion_claimed).lower()
assert not any(_n in c for _n in ('not tangent', 'no tangent', 'secant', 'does not touch')), \\
    'distance equals the radius, so the line is tangent; the claim denies it'"""),

    "recurrence_cycle_periodicity": (
        "assert 'period' in c",
        """assert not any(_n in c for _n in ('not period', 'aperiodic', 'non-period')), \\
    'the cycle closes, so the sequence is periodic; the claim denies it'"""),

    "inscribed_regular_hexagon_decomposition": (
        "assert 'six' in c",
        """assert not any(_n in c for _n in ('not equilateral', 'scalene', 'isosceles only')), \\
    'the decomposition yields equilateral triangles; the claim denies it'"""),
}

KEEP_DISCRIMINATING = [
    "positive_derivative_implies_increasing",   # increasing vs decreasing
    "first_derivative_test",                    # minimum vs maximum
    "second_derivative_test",                   # minimum vs maximum
    "matrix_invertible_det_criterion",          # invertible vs singular
    "trapezium_rule_concavity_criterion",       # over- vs under-estimate
]


def pipeline_is_live(db_path: Path, quiet_minutes: float = 3.0) -> tuple[bool, str]:
    if not db_path.exists():
        return False, "no state DB"
    con = sqlite3.connect(db_path); con.row_factory = sqlite3.Row
    cur = con.cursor()
    cur.execute("SELECT COUNT(*) n FROM problems WHERE status IN ('ANNOTATING','CORRECTING','MERGING')")
    busy = cur.fetchone()["n"]
    cur.execute("SELECT MAX(ts) t FROM llm_calls")
    last = cur.fetchone()["t"] or 0
    con.close()
    age = (time.time() - last) / 60 if last else 1e9
    if busy:
        return True, f"{busy} problem(s) mid-flight"
    if age < quiet_minutes:
        return True, f"last LLM call {age:.1f} min ago"
    return False, f"idle for {age:.1f} min"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    live, detail = pipeline_is_live(config.DB_PATH)
    if live and not args.force:
        print(f"REFUSING: pipeline looks live — {detail}.")
        return 2
    print(f"pipeline check: {detail}\n")

    registry = json.loads(Path(config.REGISTRY_PATH).read_text(encoding="utf-8"))
    th = registry["known_theorems"]
    changed, missed = [], []
    for tid, (needle, replacement) in RELAX.items():
        if tid not in th:
            missed.append(f"{tid} (not in registry)"); continue
        body = str(th[tid].get("verification") or "")
        line = next((ln for ln in body.splitlines() if needle in ln), None)
        if line is None:
            missed.append(f"{tid} (gate not found — already fixed?)"); continue
        th[tid]["verification"] = body.replace(line, replacement)
        changed.append(tid)

    print(f"RELAXED (vocabulary-only gates removed, contradiction guard kept): {len(changed)}")
    for t in changed:
        print(f"  - {t}")
    if missed:
        print("SKIPPED:")
        for m in missed:
            print(f"  - {m}")
    print(f"\nKEPT (the word discriminates the conclusion from its opposite): {len(KEEP_DISCRIMINATING)}")
    for t in KEEP_DISCRIMINATING:
        print(f"  - {t}")

    if not args.apply:
        print("\nDry run. Re-run with --apply to write.")
        return 0

    backup = Path(str(config.REGISTRY_PATH) + f".bak.{int(time.time())}")
    shutil.copy2(config.REGISTRY_PATH, backup)
    registry["registry_generation"] = registry.get("registry_generation", 0) + 1
    config.save_json_atomic(config.REGISTRY_PATH, registry)
    print(f"\nwritten. backup: {backup.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
