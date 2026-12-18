"""Published prompting baselines for the MathTypes hard set.

Four literature methods (Program of Thoughts, Plan-and-Solve, PedCoT,
SelfCheck) run over the exact same 160 questions, model registry, key pools,
LiteLLM wrapper and answer comparators as exam_eval/run_hardset.py's direct
baseline -- so the only thing that varies between rows of the comparison
table is the prompting scaffold.

See README.md for each method's provenance and its deviations from the
published version.
"""
