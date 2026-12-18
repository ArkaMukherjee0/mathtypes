"""
MathTypes Documentation Generator

Reads mathtypes.json and annotations/*.json to regenerate the mutable
sections of mathtypes.md while preserving manually-written sections.

Sections and their update strategy:
  - Overview / Design Principles / Type Anatomy  → MANUAL (preserved)
  - Type Registry                                → AUTO (from mathtypes.json)
  - Known Theorems                               → AUTO (from mathtypes.json)
  - Dependency Graph                             → AUTO (reference to PNG)
  - Category Summary                             → AUTO (from mathtypes.json)
  - Coverage Summary                             → AUTO (from annotations/)
  - Metrics definitions                          → MANUAL (preserved)
  - Changelog                                    → AUTO (append new entries)

Usage:
    python generate_docs.py                  # regenerate mathtypes.md
    python generate_docs.py --diff           # show what would change
    python generate_docs.py --check          # exit 1 if docs are stale
"""

import json
import os
import sys
from pathlib import Path
from datetime import date


def load_registry(path=str(Path(__file__).resolve().parents[1] / "mathtypes_v0.2.0" / "registry.json")):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def load_all_annotations(annotations_dir=str(Path(__file__).resolve().parents[1] / "mathtypes_v0.2.0" / "annotations")):
    annotations = []
    ann_path = Path(annotations_dir)
    if ann_path.exists():
        for f in sorted(ann_path.glob("*.json")):
            if "_flow" not in f.name:  # skip flow PNGs
                with open(f, encoding='utf-8') as fh:
                    annotations.append(json.load(fh))
    return annotations


def generate_type_entry(idx, type_id, typedef):
    """Generate a single type registry entry in markdown."""
    lines = []

    # header
    display_idx = "∞" if type_id == "informal_step" else str(idx)
    name = typedef["name"]
    suffix = " (Escape Type)" if type_id == "informal_step" else ""
    lines.append(f"### {display_idx}. {name}{suffix}")
    lines.append("")

    # ID
    lines.append(f"- **ID**: `{type_id}`")

    # Category
    lines.append(f"- **Category**: `{typedef.get('category', 'unknown')}`")

    # Description
    lines.append(f"- **Description**: {typedef['description']}")

    # Signature
    sig = typedef.get("signature", {})
    inputs = sig.get("inputs", {})
    output = sig.get("output", "Unknown")
    input_str = ", ".join(f"{k}: {v}" for k, v in inputs.items())
    lines.append(f"- **Signature**: `({input_str}) → {output}`")

    # Preconditions
    preconds = typedef.get("preconditions", [])
    if preconds:
        lines.append("- **Preconditions**:")
        for p in preconds:
            lines.append(f"  - {p}")
    else:
        lines.append("- **Preconditions**: None (always valid to invoke)")

    # Verify
    verify = typedef.get("verify", {})
    method = verify.get("method", "none")
    code = verify.get("code")
    if code:
        lines.append("- **Verify**:")
        lines.append("  ```python")
        # split long code lines for readability
        for code_line in code.split("; "):
            lines.append(f"  {code_line}")
        lines.append("  ```")
    else:
        lines.append(f"- **Verify**: `None` — marked as `UNVERIFIED`")

    # Depends On
    deps = typedef.get("depends_on", [])
    if not deps:
        lines.append("- **Depends On**: `[]` (root type — takes raw problem input)")
    elif deps == ["*"]:
        lines.append("- **Depends On**: `[*]` (can follow any type)")
    else:
        dep_str = ", ".join(deps)
        lines.append(f"- **Depends On**: `[{dep_str}]`")

    # Tags
    tags = typedef.get("tags", [])
    if tags:
        tag_str = ", ".join(f"`{t}`" for t in tags)
        lines.append(f"- **Tags**: {tag_str}")

    # Source problem
    source = typedef.get("source_problem")
    if source:
        lines.append(f"- **Source Problem**: {source}")

    lines.append("")
    lines.append("---")
    lines.append("")

    return "\n".join(lines)


def generate_type_registry(registry):
    """Generate the full Type Registry section."""
    lines = ["## Type Registry", ""]

    types = registry["types"]
    # separate regular types from informal_step
    regular = {k: v for k, v in types.items() if k != "informal_step"}
    informal = types.get("informal_step")

    for idx, (type_id, typedef) in enumerate(regular.items(), 1):
        lines.append(generate_type_entry(idx, type_id, typedef))

    # informal_step always goes last
    if informal:
        lines.append(generate_type_entry("∞", "informal_step", informal))

    return "\n".join(lines)


def generate_known_theorems(registry):
    """Generate Known Theorems section from registry.json known_theorems."""
    types = registry["types"]
    theorems = registry.get("known_theorems", {})

    if "apply_theorem" not in types:
        return ""

    lines = [
        "## Known Theorems Registry",
        "",
        "`ApplyTheorem` is a parameterized type — its verification depends on which",
        "theorem is being applied. Each theorem below defines its conditions and",
        "verification logic.",
        "",
        f"*{len(theorems)} theorem(s) registered.*",
        "",
        "| Theorem ID | Domain | Conditions | Conclusion | Verification | Source |",
        "|---|---|---|---|---|---|",
    ]

    for tid, theorem in theorems.items():
        domain = theorem.get("domain", "?")
        conditions = theorem.get("conditions", "")
        conclusion = theorem.get("conclusion", "")
        verification = theorem.get("verification", "")
        source = theorem.get("source_problem", "")
        lines.append(
            f"| `{tid}` | {domain} | {conditions} | {conclusion} | "
            f"`{verification}` | {source} |"
        )

    if not theorems:
        lines.append("| *(none yet)* | | | | | |")

    lines.extend(["", "---", ""])
    return "\n".join(lines)


def generate_category_summary(registry):
    """Generate category breakdown."""
    types = registry["types"]
    categories = registry.get("categories", {})

    cat_counts = {}
    for type_id, typedef in types.items():
        if type_id == "informal_step":
            continue
        cat = typedef.get("category", "unknown")
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

    lines = [
        "## Category Summary",
        "",
        "| Category | Types | Description |",
        "|---|---|---|",
    ]

    for cat, info in categories.items():
        count = cat_counts.get(cat, 0)
        desc = info.get("description", "")
        lines.append(f"| `{cat}` | {count} | {desc} |")

    total = sum(cat_counts.values())
    lines.append(f"| **Total** | **{total}** | *(excluding InformalStep)* |")
    lines.append("")
    lines.append("---")
    lines.append("")

    return "\n".join(lines)


def generate_dependency_graph_section(registry):
    """Generate dependency graph section referencing the auto-generated PNG."""
    types = registry["types"]

    # derive edges from per-type depends_on (single source of truth)
    edges = {}
    for type_id, typedef in types.items():
        if type_id == "informal_step":
            continue
        edges[type_id] = typedef.get("depends_on", [])

    # compute stats
    n_types = len(edges)
    n_edges = sum(len(v) for v in edges.values() if v != ["*"])
    roots = [k for k, v in edges.items() if not v or v == []]
    all_deps = set()
    for v in edges.values():
        if v != ["*"]:
            all_deps.update(v)
    terminals = [k for k in edges if k not in all_deps]

    lines = [
        "## Dependency Graph",
        "",
        "Types form a DAG (directed acyclic graph) where edges represent",
        '"can consume output of." This graph is used to:',
        "",
        "1. Validate step chains (a `SelectAnswer` cannot follow `InformalStep` without an intermediate verified step)",
        "2. Identify redundant types (types that are strict compositions of others)",
        "3. Prune the grammar by merging types with identical dependency profiles",
        "",
        "**Auto-generated from `mathtypes.json` — see `mathtypes_dependency_graph.png`**",
        "",
        f"- **Types**: {n_types} (excluding InformalStep)",
        f"- **Edges**: {n_edges}",
        f"- **Root types** (no dependencies): {', '.join(f'`{r}`' for r in roots)}",
        f"- **Terminal types** (no consumers): {', '.join(f'`{t}`' for t in terminals)}",
        "",
        "To regenerate: `python draw_dependency_graph.py`",
        "",
        "---",
        "",
    ]
    return "\n".join(lines)


def generate_coverage_summary(annotations):
    """Generate aggregate coverage stats from annotations."""
    if not annotations:
        return ""

    total_steps = 0
    verified_steps = 0
    informal_steps = 0
    all_types_used = set()
    problems = []

    for ann in annotations:
        summary = ann.get("summary", {})
        total_steps += summary.get("total_steps", 0)
        verified_steps += summary.get("verified_steps", 0)
        informal_steps += summary.get("informal_steps", 0)
        all_types_used.update(summary.get("types_used", []))
        problems.append({
            "id": ann["problem_id"],
            "source": ann.get("source", "?"),
            "steps": summary.get("total_steps", 0),
            "coverage": summary.get("type_coverage", 0),
            "types": summary.get("unique_types_used", 0),
        })

    coverage = (total_steps - informal_steps) / total_steps if total_steps else 0

    lines = [
        "## Coverage Summary",
        "",
        f"*Auto-generated from {len(annotations)} annotated problem(s).*",
        "",
        f"- **Total steps annotated**: {total_steps}",
        f"- **Deterministically verified**: {verified_steps} ({verified_steps/total_steps*100:.0f}%)" if total_steps else "",
        f"- **Informal (unverified) steps**: {informal_steps}",
        f"- **Type coverage**: {coverage*100:.0f}%",
        f"- **Unique types used**: {len(all_types_used)}",
        "",
        "| Problem | Source | Steps | Coverage | Types Used |",
        "|---|---|---|---|---|",
    ]

    for p in problems:
        lines.append(
            f"| {p['id']} | {p['source']} | {p['steps']} | "
            f"{p['coverage']*100:.0f}% | {p['types']} |"
        )

    lines.append("")
    lines.append("---")
    lines.append("")

    return "\n".join(lines)


def generate_changelog(registry, annotations):
    """Generate changelog from type source_problem provenance."""
    types = registry["types"]

    # Group types by version
    versions = {}
    for type_id, typedef in types.items():
        ver = typedef.get("added_in", "unknown")
        source = typedef.get("source_problem", "N/A")
        if ver not in versions:
            versions[ver] = []
        versions[ver].append((type_id, typedef["name"], source))

    lines = [
        "## Changelog",
        "",
        "| Version | Date | Changes |",
        "|---|---|---|",
    ]

    today = date.today().isoformat()
    for ver, type_list in versions.items():
        type_names = ", ".join(f"`{name}`" for _, name, _ in type_list
                              if name != "InformalStep")
        sources = set(s for _, _, s in type_list if s)
        source_str = ", ".join(sources) if sources else "N/A"
        lines.append(
            f"| {ver} | {today} | "
            f"Added {type_names} from {source_str} |"
        )

    lines.append("")
    return "\n".join(lines)


# ─── Manual sections (preserved verbatim) ───────────────────────────

HEADER = """# MathTypes: A Lightweight Type System for Mathematical Reasoning Verification

> **Version**: {version}
> **Scope**: SAT Math (pilot), extensible to JEE Advanced, MathVista, MMMU-Math
> **Status**: Phase 1 — Type discovery via manual annotation

---

## Overview

MathTypes defines a set of atomic, composable operation types for mathematical
reasoning steps. Each type represents a single verifiable transformation that
can be checked deterministically using a CAS backend (SymPy).

### Design Principles

1. **Atomicity**: Each type performs exactly one logical operation. "Substitute then simplify" is two types, not one.
2. **Composability**: Complex reasoning emerges from chaining atomic types. Types may depend on outputs of other types.
3. **Verifiability**: Every type has a concrete verification procedure. If a step cannot be verified, it uses the `InformalStep` escape type.
4. **Minimality**: Prefer fewer, more general types over many specialized ones. A new type is justified only when no composition of existing types captures the operation.

### Type Anatomy

Every type is defined by the following fields:

| Field | Description |
|---|---|
| `id` | Unique snake_case identifier (e.g., `solve_linear`) |
| `name` | Human-readable name (e.g., `SolveLinear`) |
| `category` | Domain grouping (e.g., `algebra`, `calculus`, `set_theory`, `terminal`) |
| `description` | Plain-English explanation of what this type does |
| `signature` | Input and output types: `(input_1: Type, input_2: Type, ...) → OutputType` |
| `preconditions` | What must be true for this operation to be valid |
| `verify` | SymPy verification logic (pseudocode or actual code) |
| `depends_on` | List of type IDs this type can consume output from (for dependency graph) |
| `examples` | At least one worked example showing input → output |
| `tags` | Searchable keywords for agentic retrieval |

---

"""

METRICS_SECTION = """## Metrics

For any problem set annotated with MathTypes, report:

- **Type Coverage**: % of solution steps expressible as non-`InformalStep` types
- **Verification Rate**: % of non-`InformalStep` steps that pass SymPy verification
- **Error Localization Precision**: When the model's answer is wrong, does the verifier correctly identify the first erroneous step?
- **Type Vocabulary Size**: Number of unique types used (smaller = more compositional)

---

"""


def generate_full_docs(registry, annotations):
    """Assemble the complete mathtypes.md."""
    version = registry.get("mathtypes_version", "0.1.0-alpha")

    parts = [
        HEADER.format(version=version),
        generate_type_registry(registry),
        generate_known_theorems(registry),
        generate_dependency_graph_section(registry),
        generate_category_summary(registry),
        generate_coverage_summary(annotations),
        METRICS_SECTION,
        generate_changelog(registry, annotations),
    ]

    return "\n".join(parts)


def find_missing_types(registry, current_md_path=str(Path(__file__).resolve().parents[1] / "mathtypes_v0.2.0" / "documentation.md")):
    """Find types in JSON that are missing from current docs."""
    try:
        with open(current_md_path, encoding='utf-8') as f:
            current = f.read()
    except FileNotFoundError:
        return list(registry["types"].keys())

    missing = []
    for type_id, typedef in registry["types"].items():
        # check if the type's name appears as a heading in the docs
        if f"### " not in current or typedef["name"] not in current:
            missing.append((type_id, typedef["name"]))

    return missing


def find_missing_theorems(registry, current_md_path=str(Path(__file__).resolve().parents[1] / "mathtypes_v0.2.0" / "documentation.md")):
    """Find theorems in JSON that are missing from current docs."""
    try:
        with open(current_md_path, encoding='utf-8') as f:
            current = f.read()
    except FileNotFoundError:
        return list(registry.get("known_theorems", {}).keys())

    missing = []
    for theorem_id in registry.get("known_theorems", {}):
        if f"`{theorem_id}`" not in current:
            missing.append(theorem_id)

    return missing


if __name__ == "__main__":
    registry = load_registry()
    annotations = load_all_annotations(str(Path(__file__).resolve().parents[1] / "mathtypes_v0.2.0" / "annotations"))

    if "--check" in sys.argv:
        missing_types = find_missing_types(registry)
        missing_theorems = find_missing_theorems(registry)
        is_stale = bool(missing_types) or bool(missing_theorems)

        if missing_types:
            print(f"STALE: {len(missing_types)} type(s) missing from docs:")
            for tid, name in missing_types:
                print(f"  - {name} ({tid})")
        if missing_theorems:
            print(f"STALE: {len(missing_theorems)} theorem(s) missing from docs:")
            for tid in missing_theorems:
                print(f"  - {tid}")

        if is_stale:
            sys.exit(1)
        else:
            print("Docs are up to date.")
            sys.exit(0)

    elif "--diff" in sys.argv:
        missing_types = find_missing_types(registry)
        missing_theorems = find_missing_theorems(registry)

        if missing_types:
            print(f"Types missing from docs:")
            for tid, name in missing_types:
                print(f"  + {name} ({tid})")
        if missing_theorems:
            print(f"Theorems missing from docs:")
            for tid in missing_theorems:
                print(f"  + {tid}")
        if not missing_types and not missing_theorems:
            print("No missing types or theorems.")

        print(f"\nAnnotated problems: {len(annotations)}")
        print("Run without --diff to regenerate.")

    else:
        doc = generate_full_docs(registry, annotations)
        with open(str(Path(__file__).resolve().parents[1] / "mathtypes_v0.2.0" / "documentation.md"), "w", encoding='utf-8') as f:
            f.write(doc)
        print(f"Regenerated documentation.md")
        print(f"  Types: {len(registry['types'])}")
        print(f"  Theorems: {len(registry.get('known_theorems', {}))}")
        print(f"  Annotations: {len(annotations)}")
        missing_t = find_missing_types(registry)
        missing_th = find_missing_theorems(registry)
        print(f"  Missing check: {len(missing_t)} types, {len(missing_th)} theorems")