"""Registry load/save/merge and prompt-formatting helpers.

Ports (near-verbatim) from tools/gemini_automation_tool/pipeline.py:
  - format_registry_for_prompt / format_theorems_for_prompt (:54-113)
  - merge_types_into_registry / merge_theorems_into_registry (:235-298)
  - stage_proposals (:219-232)

Changes from the original:
  - save uses config.save_json_atomic (temp file + os.replace) instead of a
    bare json.dump, so a crash mid-write can't truncate registry.json.
  - a `registry_generation` counter is bumped on every merge so the
    orchestrator/GUI can detect "the registry changed under me" without
    diffing the whole file.
"""

from __future__ import annotations

import ast
import builtins
import re
from datetime import date
from pathlib import Path
from typing import Any

from . import config, validate


def load_registry(path: Path | None = None) -> dict:
    reg = config.load_json(path or config.REGISTRY_PATH)
    reg.setdefault("registry_generation", 0)
    return reg


def save_registry(registry: dict, path: Path | None = None) -> None:
    config.save_json_atomic(path or config.REGISTRY_PATH, registry)


def load_all_registries() -> dict:
    """Every session's registry merged into one read-only view.

    For questions about the type system as a whole rather than about one
    exam's slice of it — auditing, cross-registry duplicate hunting, and the
    audit regression tests, which assert properties of entries (this
    verification body accepts a true claim and rejects a false one) that hold
    wherever the entry now lives.

    A few entries appear in more than one file on purpose: the per-exam split
    duplicated rather than moved anything cited by a finished annotation in
    another family, so `solve_polynomial` and `exponential_log_inverse` are in
    both registry.json and registries/oxford_tmua.json. They are identical
    copies, so first-wins is well defined. NEVER write back through this —
    merging five registries and saving would collapse the split.
    """
    merged: dict = {"types": {}, "known_theorems": {}, "categories": {}}
    for spec in config.SESSIONS.values():
        try:
            reg = load_registry(spec.registry_path)
        except FileNotFoundError:
            continue
        for key in ("types", "known_theorems", "categories"):
            for entry_id, entry in reg.get(key, {}).items():
                merged[key].setdefault(entry_id, entry)
        for key, value in reg.items():
            if key not in merged and key not in ("registry_generation", "session", "scope"):
                merged[key] = value
    return merged


def format_registry_for_prompt(registry: dict) -> str:
    lines = []
    for type_id, typedef in registry["types"].items():
        sig = typedef.get("signature", {})
        inputs = sig.get("inputs", {})
        output = sig.get("output", "?")
        input_str = ", ".join(f"{k}: {v}" for k, v in inputs.items())

        lines.append(f"### `{type_id}` ({typedef['name']})")
        lines.append(f"- **Category**: {typedef.get('category', '?')}")
        lines.append(f"- **Signature**: `({input_str}) → {output}`")
        lines.append(f"- **Description**: {typedef['description']}")

        preconds = typedef.get("preconditions", [])
        if preconds:
            lines.append(f"- **Preconditions**: {'; '.join(preconds)}")

        verify = typedef.get("verify", {})
        method = verify.get("method", "none")
        lines.append(f"- **Verify method**: `{method}`" + (
            " (dispatch is fixed by this method name — see the allowed list below; "
            "the `code` field, if any, is documentation only and is never executed)"
            if method != "none" else ""
        ))

        deps = typedef.get("depends_on", [])
        if deps and deps != ["*"]:
            lines.append(f"- **Depends On**: {', '.join(deps)}")

        tags = typedef.get("tags", [])
        if tags:
            lines.append(f"- **Tags**: {', '.join(tags)}")

        lines.append("")

    return "\n".join(lines)


def format_verify_methods_for_prompt() -> str:
    """Renders validate.VERIFY_METHOD_DESCRIPTIONS — the single source of
    truth both annotate_fused.md and review.md inject this from, so adding
    a new dispatch strategy (like sympy_subs_equation this session) updates
    every prompt that lists valid methods automatically instead of needing
    each one hand-edited and inevitably drifting out of sync."""
    lines = []
    for method, (desc, fields) in validate.VERIFY_METHOD_DESCRIPTIONS.items():
        lines.append(f"- `{method}` — {desc} **Expected fields**: {fields}")
    lines.append(
        f"- `{validate.NEEDS_NEW_METHOD_SENTINEL}` — none of the above genuinely fit. Sanctioned "
        f"escape valve, not a failure: say so explicitly with a real justification. Routed to a "
        f"human for engineering review (a new dispatch strategy has to actually be written and "
        f"wired up before it can be used), not merged automatically either way."
    )
    return "\n".join(lines)


def _cell(value: Any) -> str:
    """One markdown table cell. A theorem's `verification` is real executable
    code (verifier.py:_verify_theorem_lookup runs it), and seven of them are
    multi-line functions — emitted raw, every line after the first lands
    outside the table and corrupts every row below it. Collapse whitespace
    and escape pipes so the table survives; the stored value is untouched."""
    return " ".join(str(value or "").split()).replace("|", "\\|")


# Names verifier.verify_theorem_lookup always injects into the exec namespace,
# so they are never condition keys the annotator has to supply.
_VERIFIER_NAMESPACE = {
    "sympy", "math", "Rational", "sqrt", "pi",
    "claimed_result", "conclusion", "conclusion_claimed", "conditions",
}

# Identifier-shaped literals that are values, flags or SymPy API — not keys.
_NON_KEY_LITERALS = {
    "true", "false", "yes", "no", "none", "x", "t", "n",
    "sin", "cos", "tan", "real", "positive", "integer", "nonzero",
}


def theorem_input_names(verification_code: str) -> list[str]:
    """The condition keys a theorem's verification reads as bare names.

    This is the only part of the verification body the ANNOTATOR needs: the
    verifier binds each `conditions` entry as a bare name, so an annotation
    that supplies `derivative` where the body reads `derivative_expr` raises
    NameError and the step lands as ERROR rather than FAIL — an expensive,
    silent way to lose verification coverage. Surfacing the contract lets the
    body itself be dropped from the annotator's prompt (see
    format_theorems_for_prompt(include_verification=False)), which matters
    because the theorem table is ~87% of the registry block and the bodies
    are most of its bulk."""
    code = str(verification_code or "")
    if not code.strip() or code.strip() == "NEEDS_NEW_VERIFICATION":
        return []
    names: set[str] = set()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        # Malformed body: fall back to the indirect accesses, which are the
        # ones most likely to be missed by eye anyway.
        return sorted(set(re.findall(r"conditions(?:\.get)?[\(\[]\s*['\"]([A-Za-z_]\w*)['\"]", code)))

    # A name that is READ BEFORE it is first ASSIGNED came from the injected
    # namespace, so it is a condition key. The commonest idiom in these
    # bodies — `a = sympy.sympify(str(a))` — both reads and rebinds `a`;
    # treating every assignment target as local silently dropped exactly the
    # keys the annotator most needs.
    first_load: dict[str, tuple[int, int]] = {}
    first_store: dict[str, tuple[int, int]] = {}

    # An assignment binds its target only AFTER the whole right-hand side has
    # been evaluated, so a target's own (line, col) understates when the bind
    # happens — in `integrand = sympy.sympify(str(integrand))` the target sits
    # at column 0 while the read of the injected value sits further right on
    # the same line. Dating the store from the end of the statement restores
    # execution order and keeps that read visible as a condition key.
    store_pos_override: dict[int, tuple[int, int]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            end = (getattr(node, "end_lineno", node.lineno) or node.lineno,
                   getattr(node, "end_col_offset", 0) or 0)
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                for sub in ast.walk(t):
                    if isinstance(sub, ast.Name):
                        store_pos_override[id(sub)] = end

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            pos = (getattr(node, "lineno", 0), getattr(node, "col_offset", 0))
            if isinstance(node.ctx, ast.Load):
                table = first_load
            else:
                table = first_store
                pos = store_pos_override.get(id(node), pos)
            if node.id not in table or pos < table[node.id]:
                table[node.id] = pos
    read_before_assigned = {
        n for n, lp in first_load.items()
        if n not in first_store or lp < first_store[n]
    }

    # Two kinds of binding. A parameter or an import is local no matter what
    # the read order looks like — `def _eq(s): s = str(s).strip()` reads `s`
    # before rebinding it, but `s` is the helper's own argument, not an
    # injected condition. Only a module-level rebind can be a condition key.
    hard_bound: set[str] = set()
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            hard_bound.add(node.name)
            args = node.args
            for a in list(args.args) + list(args.kwonlyargs) + list(args.posonlyargs):
                hard_bound.add(a.arg)
            # *args / **kwargs are parameters too — omitting them leaked the
            # vararg name (e.g. `names`) out as a phantom condition key.
            for a in (args.vararg, args.kwarg):
                if a is not None:
                    hard_bound.add(a.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                hard_bound.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            hard_bound.add(node.name)
        elif isinstance(node, ast.comprehension):
            # `[s for s in expr]` writes its target after the element
            # expression textually, so read-order would wrongly rescue it.
            for sub in ast.walk(node.target):
                if isinstance(sub, ast.Name):
                    hard_bound.add(sub.id)

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            names.add(node.id)

    # conditions.get('k') / conditions['k'] never appear as bare Names.
    names |= set(re.findall(r"conditions(?:\.get)?[\(\[]\s*['\"]([A-Za-z_]\w*)['\"]", code))

    # Several bodies route every lookup through a local helper — `_need('plane1')`,
    # `_pick('polynomial', 'poly', ...)` — so the key never sits next to
    # `conditions` at all. Where the body touches the conditions dict, treat
    # identifier-shaped string literals as candidate keys: listing an
    # alternative spelling costs a few tokens, while missing a required key
    # makes every use of the theorem ERROR.
    if "conditions" in code:
        literals = set(re.findall(r"['\"]([A-Za-z_]\w*)['\"]", code))
        names |= {s for s in literals if s.lower() not in _NON_KEY_LITERALS}

    names -= hard_bound | (bound - read_before_assigned) | _VERIFIER_NAMESPACE | set(dir(builtins))
    return sorted(n for n in names if not n.startswith("_"))


def _scans_conditions_dynamically(code: str) -> bool:
    """True when the body computes its keys at runtime, so no static list can
    be complete — `for k in conditions`, `conditions.items()`, numbered keys
    like `event1_prob`, per-symbol flags like `a_nonzero`.

    Deliberately AST-based: the giveaway is a `conditions` lookup whose key is
    not a literal. An earlier regex version also matched `startswith(`, which
    appears in the `_eq` helper shared by most bodies, and misfired on 28 of
    65 theorems — throwing away most of the saving to guard against nothing.

    One exemption, for the `_get('a', 'b') / _need(label, 'a', 'b')` prelude the
    audit scripts share. Its lookup is `conditions[n]` where `n` is the helper's
    own loop variable over literal alternatives, so the key IS static — it just
    sits at the call site. Without the exemption every body written against that
    prelude fell through to the full-code branch of
    format_theorems_for_prompt(include_verification=False): measured on the
    2026-09-17 CMI audit, that alone took the theorem block from 61k to 90k
    chars, which is the opposite of what that flag exists to do."""
    try:
        tree = ast.parse(str(code or ""))
    except SyntaxError:
        return False

    def _is_conditions(node) -> bool:
        return isinstance(node, ast.Name) and node.id == "conditions"

    # names bound inside each function body — params, assignments, loop targets
    helper_local: set[str] = set()
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        a = fn.args
        for arg in (list(a.args) + list(a.kwonlyargs) + list(a.posonlyargs)
                    + [x for x in (a.vararg, a.kwarg) if x is not None]):
            helper_local.add(arg.arg)
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                helper_local.add(sub.id)

    def _static_key(node) -> bool:
        """A literal key, or a helper's local standing in for one."""
        return (isinstance(node, ast.Constant)
                or (isinstance(node, ast.Name) and node.id in helper_local))

    for node in ast.walk(tree):
        # conditions[expr] with a non-literal key
        if isinstance(node, ast.Subscript) and _is_conditions(node.value):
            if not _static_key(node.slice):
                return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr, owner = node.func.attr, node.func.value
            if _is_conditions(owner):
                if attr in ("items", "keys", "values"):
                    return True
                # conditions.get(<non-literal>)
                if attr == "get" and node.args and not _static_key(node.args[0]):
                    return True
        # for k in conditions
        if isinstance(node, ast.For) and _is_conditions(node.iter):
            return True

    # sorted(conditions) / list(conditions) — a dynamic scan only when the
    # result is ITERATED or INDEXED. The same call inside an assertion message
    # ("tried %r, got keys %r") only names the keys that were missing, and
    # cannot introduce one; treating it as a scan pushed the whole body into
    # the annotator's prompt for the sake of a diagnostic string.
    enumerating: set[int] = set()
    for node in ast.walk(tree):
        for it in ([node.iter] if isinstance(node, (ast.For, ast.comprehension)) else []):
            enumerating.add(id(it))
        if isinstance(node, ast.Subscript):
            enumerating.add(id(node.value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in ("sorted", "list", "set") \
                and node.args and _is_conditions(node.args[0]) \
                and id(node) in enumerating:
            return True
    return False


def format_theorems_for_prompt(registry: dict, include_verification: bool = True) -> str:
    """`include_verification=False` swaps the executable body for the list of
    condition keys it reads. The reviewer keeps the full body — judging
    whether a verification can actually fail is its core duty — while the
    annotator, which only has to invoke a theorem with correctly named
    inputs, stops paying for code it never reads. The body is re-sent on
    every correction and justification turn too, since those replay the
    whole conversation, so the saving compounds."""
    theorems = registry.get("known_theorems", {})
    if not theorems:
        return "No theorems registered yet."

    last = "Verification" if include_verification else "Required input keys"
    lines = [
        f"| Theorem ID | Domain | Conditions | Conclusion | {last} |",
        "|---|---|---|---|---|",
    ]
    for tid, theorem in theorems.items():
        body = theorem.get("verification")
        if include_verification:
            tail = f"`{_cell(body)}`"
        else:
            keys = theorem_input_names(body)
            if keys and not _scans_conditions_dynamically(str(body or "")):
                tail = ", ".join(f"`{k}`" for k in keys)
            elif len(str(body or "").strip()) > 60:
                # Extraction found nothing in a body substantial enough to
                # need inputs, so it was defeated by an indirection we don't
                # model. Showing the code costs tokens; claiming "no inputs"
                # costs every use of this theorem. Fall back to the code.
                tail = f"`{_cell(body)}`"
            else:
                tail = "—"
        lines.append(
            f"| `{tid}` | {_cell(theorem.get('domain', '?'))} | {_cell(theorem.get('conditions'))} | "
            f"{_cell(theorem.get('conclusion'))} | {tail} |"
        )
    return "\n".join(lines)


def stage_proposals(new_types: list[dict], new_theorems: list[dict], problem_id: str,
                     annotator_slug: str) -> Path | None:
    if not new_types and not new_theorems:
        return None
    config.STAGING_DIR.mkdir(parents=True, exist_ok=True)
    staging_file = config.STAGING_DIR / f"{problem_id}__{annotator_slug}_staged.json"
    config.save_json_atomic(staging_file, {
        "source_problem": problem_id,
        "annotator": annotator_slug,
        "staged_date": date.today().isoformat(),
        "types": new_types or [],
        "theorems": new_theorems or [],
    })
    return staging_file


def stage_needs_new_method_type(type_proposal: dict, problem_id: str) -> Path:
    """Separate from stage_proposals/merge_types_into_registry: a type whose
    verify.method is NEEDS_NEW_METHOD can't be merged into registry.json at
    all — dispatch would fail on every use, silently reintroducing the exact
    class of bug substitute_subexpression had. It needs a human to actually
    write and wire up a new verify_* function first, which is engineering,
    not data review. pipeline/promote_verify_method.py is the explicit,
    separate step that promotes one of these once that landed."""
    config.NEEDS_NEW_METHOD_STAGING_DIR.mkdir(parents=True, exist_ok=True)
    path = config.NEEDS_NEW_METHOD_STAGING_DIR / f"{type_proposal['id']}.json"
    config.save_json_atomic(path, {
        "source_problem": problem_id,
        "staged_date": date.today().isoformat(),
        "type_proposal": type_proposal,
    })
    return path


def merge_types_into_registry(registry: dict, new_types: list[dict], problem_id: str,
                               approved_by: str = "human") -> dict:
    version = registry.get("mathtypes_version", "0.2.0-alpha")
    for nt in new_types:
        type_id = nt["id"]
        if type_id in registry["types"]:
            continue  # already merged (e.g. two annotators proposed the same id)
        if validate.is_needs_new_method(nt):
            # Should have been routed to stage_needs_new_method_type before
            # ever reaching here — skip rather than merge a type whose
            # dispatch would fail on every use.
            continue

        registry["types"][type_id] = {
            "name": nt["name"],
            "category": nt.get("category", "unknown"),
            "description": nt["description"],
            "signature": nt["signature"],
            "preconditions": nt.get("preconditions", []),
            "verify": nt.get("verify", {"method": "none", "code": None}),
            "depends_on": nt.get("depends_on", []),
            "tags": nt.get("tags", []),
            "added_in": version,
            "source_problem": problem_id,
            # Who actually approved the merge. The registry is the permanent
            # artifact; without this a type auto-merged on a reviewer model's
            # say-so in auto mode is indistinguishable from one a human read
            # and blessed, and no later analysis can separate them.
            "approved_by": approved_by,
        }

        cat = nt.get("category", "unknown")
        if cat not in registry.get("categories", {}):
            registry.setdefault("categories", {})[cat] = {
                "description": f"Auto-added category for {cat}",
                "color": "#AAAAAA",
            }

    return registry


def theorem_verification_defects(verification_code: str) -> list[str]:
    """Why this body could never reject a false claim. Empty list = it can.

    These are the defects the 2026-09-15 registry audit found in bulk — 15
    claim-blind bodies and 10 prose gates, all of which had passed the
    per-problem review that was already told to look for them. Prose in a
    prompt did not stop them; this does. See `review.md` Test 6.

    Only `merge_theorems_into_registry` calls this, so it gates the LLM
    proposal path and nothing else. An audit that writes the registry directly
    can still ship a deliberate, human-approved `NEEDS_NEW_VERIFICATION` where
    `registry_audit.md` sanctions one — that is the point of the sentinel, and
    it stays available.
    """
    code = str(verification_code or "").strip()
    defects = []
    if not code or code == "NEEDS_NEW_VERIFICATION":
        # Previously returned [] as "flagged elsewhere". Nothing flagged it, and
        # two entries sat in the JEE registry for a day with this as their whole
        # body: it execs to a NameError, which the verifier reports as ERROR
        # rather than FAIL, so the entry checked nothing while every citing step
        # silently lost its verdict. Honest at proposal time is still no check.
        return ["no executable check: the body is empty or the "
                "NEEDS_NEW_VERIFICATION sentinel, which raises NameError, so every "
                "step citing this entry lands as ERROR and the entry can never "
                "reject a false claim"]
    mentions_claim = any(tok in code for tok in ("conclusion_claimed", "claimed_result"))
    claim_in_conditions = bool(re.search(r"claimed_\w+|new_\w+|target_\w+", code))
    if not (mentions_claim or claim_in_conditions):
        defects.append(
            "claim-blind: the body never references conclusion_claimed / claimed_result, "
            "so a false claim passes exactly as a true one does")
    if not theorem_input_names(code) and "conditions" not in code:
        defects.append(
            "reads none of its own conditions, so it cannot be checking its hypotheses")
    if mentions_claim:
        asserts = re.findall(r"^\s*assert\s+(.+)$", code, re.MULTILINE)
        claim_asserts = [a for a in asserts
                         if "conclusion_claimed" in a or "claimed_result" in a]
        prose_only = claim_asserts and all(
            re.search(r"in\s+c\b|in\s+low\b|in\s+cc\b|\.lower\(\)", a) for a in claim_asserts)
        if prose_only and not re.search(r"simplify|expand|solveset|solve\(|Eq\(|==\s*0", code):
            defects.append(
                "prose-gated: every claim-side assertion is a substring test on the wording, "
                "which passes for any false claim phrased with the right word")
    if re.search(r"^\s*assert\s+True\s*$", code, re.MULTILINE):
        defects.append("contains `assert True`, which cannot fail")
    return defects


def patch_eq_evaluate_false(code: str) -> tuple[str, int]:
    """Add `evaluate=False` to bare `sympy.Eq(...)` calls.

    SymPy collapses `Eq(5, 5)` to BooleanTrue and `Eq(5, 6)` to BooleanFalse at
    construction, so a body's own `isinstance(C, sympy.Equality)` guard rejects
    a numeric conclusion as "not an equation" whether it is right or wrong.
    Applied on ingestion because it is a pure bug fix: it changes no
    mathematics, it only stops the wrapper being discarded before it is read.
    """
    out: list[str] = []
    i = n = 0
    marker = "sympy.Eq("
    while True:
        j = code.find(marker, i)
        if j == -1:
            out.append(code[i:])
            break
        out.append(code[i:j])
        depth = 0
        k = j + len(marker) - 1
        start = k + 1
        while k < len(code):
            if code[k] == '(':
                depth += 1
            elif code[k] == ')':
                depth -= 1
                if depth == 0:
                    break
            k += 1
        if 'evaluate=' in code[start:k]:
            out.append(code[j:k + 1])
        else:
            out.append(code[j:k] + ", evaluate=False)")
            n += 1
        i = k + 1
    return "".join(out), n


def merge_theorems_into_registry(registry: dict, new_theorems: list[dict], problem_id: str,
                                  approved_by: str = "human") -> dict:
    registry.setdefault("known_theorems", {})
    for nt in new_theorems:
        theorem_id = nt["theorem_id"]
        if theorem_id in registry["known_theorems"]:
            continue
        body, _ = patch_eq_evaluate_false(str(nt.get("verification", "")))
        nt = {**nt, "verification": body}
        defects = theorem_verification_defects(body)
        if defects:
            # Refused rather than landed: a body that cannot fail is worse than
            # no entry, because every future annotation that cites it records a
            # verification that never happened.
            print(f"REFUSED theorem '{theorem_id}' from {problem_id}: "
                  + "; ".join(defects))
            continue
        registry["known_theorems"][theorem_id] = {
            "domain": nt.get("domain", "unknown"),
            "conditions": nt.get("conditions", ""),
            "conclusion": nt.get("conclusion", ""),
            "verification": nt.get("verification", ""),
            "added_in": registry.get("mathtypes_version", "0.2.0-alpha"),
            "source_problem": problem_id,
            "approved_by": approved_by,
        }
    return registry


def merge_proposals(registry: dict, new_types: list[dict], new_theorems: list[dict],
                     problem_id: str, approved_by: str = "human") -> dict:
    """The single entry point the orchestrator calls on human+LLM-reviewer
    acceptance. Bumps registry_generation so anything holding a cached
    registry snapshot knows to reload. `approved_by` is "human" for the
    normal gated flow, or the reviewer model's slug when auto mode merged on
    that model's verdict alone."""
    if new_types:
        registry = merge_types_into_registry(registry, new_types, problem_id, approved_by)
    if new_theorems:
        registry = merge_theorems_into_registry(registry, new_theorems, problem_id, approved_by)
    if new_types or new_theorems:
        registry["registry_generation"] = registry.get("registry_generation", 0) + 1
    return registry
