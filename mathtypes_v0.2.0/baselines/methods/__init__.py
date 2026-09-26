"""Method registry.

Each module exposes `solve(q, session, cfg) -> common.MethodResult` and a
`NAME`. The runner never imports a method module directly -- it looks the
name up here, so adding a baseline is one import plus one dict entry.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import cot_registry, pedcot, pot, ps, selfcheck, symcode


@dataclass
class MethodConfig:
    """Per-run knobs. Every field lands in the result cell's
    `method.config`, so a cell is self-describing about the budget it ran
    under -- necessary because these caps are what make the comparison to
    MathTypes fair, and a cell run under different caps is not comparable."""

    max_calls: int = 4
    max_steps: int = 8
    selfcheck_samples: int = 2
    selfcheck_max_steps: int = 5
    exec_timeout_s: int = 10


METHODS = {
    pot.NAME: pot.solve,
    ps.NAME: ps.solve,
    pedcot.NAME: pedcot.solve,
    selfcheck.NAME: selfcheck.solve,
    symcode.NAME: symcode.solve,
    # Control arm (paper/llm-reviews/TRIAGE.md C1), not a published baseline.
    # Registered so --methods can name it, but deliberately left out of
    # METHOD_ORDER: that list is the runner's default, and a bare sweep must
    # not start spending on a control nobody asked for.
    cot_registry.NAME: cot_registry.solve,
}

# Display order for --aggregate tables: cheap-and-single-pass first, then the
# two verifier-style methods that MathTypes is most directly comparable to.
# aggregate.print_report appends any other method it finds (cot_registry).
METHOD_ORDER = [pot.NAME, ps.NAME, pedcot.NAME, selfcheck.NAME, symcode.NAME]

__all__ = ["METHODS", "METHOD_ORDER", "MethodConfig"]
