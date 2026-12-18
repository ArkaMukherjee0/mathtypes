"""
MathTypes Annotation Pipeline

Commands:
  1. `python annotation_pipeline.py prompt <problem_json>`
     → Assembles the full Gemini prompt with current registry + theorems injected

  2. `python annotation_pipeline.py ingest <gemini_output_json>`
     → Saves annotation, stages new types AND theorems for review

  3. `python annotation_pipeline.py merge <staging_file>`
     → Merges staged types and/or theorems into registry.json

  4. `python annotation_pipeline.py status`
     → Shows pipeline status

Usage:
    python annotation_pipeline.py prompt problem.json --out prompt.md
    python annotation_pipeline.py ingest gemini_output.json
    python annotation_pipeline.py ingest gemini_output.json --auto-merge
    python annotation_pipeline.py merge staging/PROBLEM_ID_staged.json --cleanup
"""

import json
import sys
import os
import argparse
from pathlib import Path
from datetime import date


# ─── Configuration ──────────────────────────────────────────────────

REGISTRY_PATH = str(Path(__file__).resolve().parents[2] / "mathtypes_v0.2.0" / "registry.json")
PROMPT_TEMPLATE_PATH = str(Path(__file__).resolve().parents[2] / "tools" / "gemini_automation_tool" / "prompt.md")
ANNOTATIONS_DIR = str(Path(__file__).resolve().parents[2] / "mathtypes_v0.2.0" / "annotations" / "jee-adv-hard")
STAGING_DIR = str(Path(__file__).resolve().parents[2] / "tools" / "gemini_automation_tool" / "staging")  # for new types awaiting review


def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def save_json(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding='utf-8') as f:
        json.dump(data, f, indent=2)
    print(f"  Saved: {path}")


# ─── COMMAND: prompt ────────────────────────────────────────────────

def format_registry_for_prompt(registry):
    """Format the type registry as a human-readable block for the prompt."""
    lines = []
    types = registry["types"]

    for type_id, typedef in types.items():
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
        code = verify.get("code")
        if code:
            lines.append(f"- **Verify**: `{code}`")
        else:
            lines.append(f"- **Verify**: None (unverified)")

        deps = typedef.get("depends_on", [])
        if deps and deps != ["*"]:
            lines.append(f"- **Depends On**: {', '.join(deps)}")

        tags = typedef.get("tags", [])
        if tags:
            lines.append(f"- **Tags**: {', '.join(tags)}")

        lines.append("")

    return "\n".join(lines)


def format_theorems_for_prompt(registry):
    """Format known theorems from registry for the prompt."""
    theorems = registry.get("known_theorems", {})

    if not theorems:
        return "No theorems registered yet."

    lines = [
        "| Theorem ID | Domain | Conditions | Conclusion | Verification |",
        "|---|---|---|---|---|",
    ]

    for tid, theorem in theorems.items():
        conditions = theorem.get("conditions", "")
        conclusion = theorem.get("conclusion", "")
        verification = theorem.get("verification", "")
        domain = theorem.get("domain", "?")
        lines.append(f"| `{tid}` | {domain} | {conditions} | {conclusion} | `{verification}` |")

    return "\n".join(lines)


def build_prompt(problem_data, registry):
    """Assemble the full prompt for Gemini."""
    with open(PROMPT_TEMPLATE_PATH, encoding='utf-8') as f:
        template = f.read()

    registry_block = format_registry_for_prompt(registry)
    template = template.replace("{{REGISTRY_PLACEHOLDER}}", registry_block)

    theorems_block = format_theorems_for_prompt(registry)
    template = template.replace("{{THEOREMS_PLACEHOLDER}}", theorems_block)

    problem_section = f"""
---

## Problem to Annotate

```json
{json.dumps(problem_data, indent=2)}
```
"""
    return template + problem_section


def cmd_prompt(args):
    """Generate the full prompt for Gemini."""
    problem = load_json(args.problem_json)
    registry = load_json(REGISTRY_PATH)
    prompt = build_prompt(problem, registry)

    if args.out:
        with open(args.out, "w", encoding='utf-8') as f:
            f.write(prompt)
        print(f"Prompt written to: {args.out}")
    else:
        print(prompt)


# ─── COMMAND: ingest ────────────────────────────────────────────────

def validate_annotation(annotation, registry):
    """Validate an annotation against the registry. Return issues."""
    issues = []
    known_types = set(registry["types"].keys())
    known_theorems = set(registry.get("known_theorems", {}).keys())

    new_type_ids = set()
    for nt in annotation.get("new_types", []):
        new_type_ids.add(nt["id"])

    new_theorem_ids = set()
    for nt in annotation.get("new_theorems", []):
        new_theorem_ids.add(nt.get("theorem_id", ""))

    for step in annotation.get("solution_steps", []):
        tid = step.get("type_id")
        if not tid:
            issues.append(f"Step {step.get('step_number')}: missing type_id")
        elif tid not in known_types and tid not in new_type_ids:
            issues.append(
                f"Step {step.get('step_number')}: type '{tid}' not in registry "
                f"and not in new_types proposal"
            )

        # check inputs match signature (if type is known)
        if tid in known_types:
            expected_inputs = set(
                registry["types"][tid].get("signature", {}).get("inputs", {}).keys()
            )
            actual_inputs = set(step.get("inputs", {}).keys())
            if expected_inputs and actual_inputs != expected_inputs:
                missing = expected_inputs - actual_inputs
                extra = actual_inputs - expected_inputs
                if missing:
                    issues.append(
                        f"Step {step.get('step_number')}: missing inputs "
                        f"{missing} for type '{tid}'"
                    )
                if extra:
                    issues.append(
                        f"Step {step.get('step_number')}: unexpected inputs "
                        f"{extra} for type '{tid}'"
                    )

        # validate theorem references in apply_theorem steps
        if tid == "apply_theorem":
            inputs = step.get("inputs", {})
            # handle both string and dict inputs
            if isinstance(inputs, dict):
                theorem_name = inputs.get("theorem", "")
            else:
                theorem_name = ""

            if (theorem_name and
                theorem_name not in known_theorems and
                theorem_name not in new_theorem_ids):
                issues.append(
                    f"Step {step.get('step_number')}: theorem '{theorem_name}' "
                    f"not in registry and not in new_theorems proposal"
                )

    return issues


def stage_proposals(new_types, new_theorems, problem_id):
    """Save new types and/or theorems to staging directory for review."""
    if not new_types and not new_theorems:
        return None

    os.makedirs(STAGING_DIR, exist_ok=True)
    staging_file = os.path.join(STAGING_DIR, f"{problem_id}_staged.json")
    save_json(staging_file, {
        "source_problem": problem_id,
        "staged_date": date.today().isoformat(),
        "types": new_types or [],
        "theorems": new_theorems or [],
    })
    return staging_file


def merge_types_into_registry(registry, new_types, problem_id):
    """Merge new types into the registry."""
    version = registry.get("mathtypes_version", "0.1.0-alpha")

    for nt in new_types:
        type_id = nt["id"]
        if type_id in registry["types"]:
            print(f"  SKIP: type '{type_id}' already exists in registry")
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
        }

        deps = nt.get("depends_on", [])
        # Also update dependency_graph.edges for backward compatibility,
        # but the canonical source of truth is each type's depends_on field.
        if "dependency_graph" in registry and "edges" in registry["dependency_graph"]:
            registry["dependency_graph"]["edges"][type_id] = deps

        cat = nt.get("category", "unknown")
        if cat not in registry.get("categories", {}):
            registry["categories"][cat] = {
                "description": f"Auto-added category for {cat}",
                "color": "#AAAAAA",
            }

        print(f"  MERGED type: '{type_id}' ({nt['name']})")

    return registry


def merge_theorems_into_registry(registry, new_theorems, problem_id):
    """Merge new theorems into the registry."""
    if "known_theorems" not in registry:
        registry["known_theorems"] = {}

    for nt in new_theorems:
        theorem_id = nt["theorem_id"]
        if theorem_id in registry["known_theorems"]:
            print(f"  SKIP: theorem '{theorem_id}' already exists in registry")
            continue

        registry["known_theorems"][theorem_id] = {
            "domain": nt.get("domain", "unknown"),
            "conditions": nt.get("conditions", ""),
            "conclusion": nt.get("conclusion", ""),
            "verification": nt.get("verification", ""),
            "added_in": registry.get("mathtypes_version", "0.1.0-alpha"),
            "source_problem": problem_id,
        }

        print(f"  MERGED theorem: '{theorem_id}' ({nt.get('domain', '?')})")

    return registry


def save_annotation(annotation, problem_id):
    """Save the annotation (without new_types/new_theorems metadata)."""
    os.makedirs(ANNOTATIONS_DIR, exist_ok=True)

    clean = {k: v for k, v in annotation.items()
             if k not in ("new_types", "new_theorems")}

    path = os.path.join(ANNOTATIONS_DIR, f"{problem_id}.json")
    save_json(path, clean)
    return path


def cmd_ingest(args):
    """Process Gemini's annotation output."""
    annotation = load_json(args.gemini_output)
    registry = load_json(REGISTRY_PATH)

    problem_id = annotation.get("problem_id", "unknown")
    print(f"\n{'='*60}")
    print(f"Ingesting annotation for: {problem_id}")
    print(f"{'='*60}")

    # validate
    issues = validate_annotation(annotation, registry)
    if issues:
        print(f"\n⚠ Validation issues:")
        for issue in issues:
            print(f"  - {issue}")
        if not args.force:
            print(f"\nUse --force to ingest despite issues.")
            sys.exit(1)
        print(f"  (Proceeding with --force)")

    # save annotation
    ann_path = save_annotation(annotation, problem_id)
    print(f"\n✓ Annotation saved: {ann_path}")

    # extract proposals
    new_types = annotation.get("new_types", [])
    new_theorems = annotation.get("new_theorems", [])
    has_proposals = bool(new_types) or bool(new_theorems)

    # display new types
    if new_types:
        print(f"\n⚡ {len(new_types)} new type(s) proposed:")
        for nt in new_types:
            print(f"  + {nt['name']} ({nt['id']}) — {nt['description'][:80]}")
            sig = nt.get('signature', {})
            inputs = sig.get('inputs', {})
            output = sig.get('output', '?')
            input_str = ", ".join(f"{k}: {v}" for k, v in inputs.items())
            print(f"    category: {nt.get('category', '?')}")
            print(f"    signature: ({input_str}) → {output}")
            print(f"    depends_on: {nt.get('depends_on', [])}")
            verify_code = nt.get('verify', {}).get('code', 'None')
            if verify_code and len(verify_code) > 100:
                print(f"    verify: {verify_code[:100]}")
            else:
                print(f"    verify: Step is unverifiable.")
            print()

    # display new theorems
    if new_theorems:
        print(f"\n⚡ {len(new_theorems)} new theorem(s) proposed:")
        for nt in new_theorems:
            print(f"  + {nt['theorem_id']} ({nt.get('domain', '?')})")
            print(f"    conditions: {nt.get('conditions', '?')}")
            print(f"    conclusion: {nt.get('conclusion', '?')}")
            print(f"    verification: {nt.get('verification', '?')}")
            print()

    # stage or auto-merge
    if has_proposals:
        if args.auto_merge:
            print("  Auto-merging into registry...")
            if new_types:
                registry = merge_types_into_registry(registry, new_types, problem_id)
            if new_theorems:
                registry = merge_theorems_into_registry(registry, new_theorems, problem_id)
            save_json(REGISTRY_PATH, registry)
        else:
            staging_path = stage_proposals(new_types, new_theorems, problem_id)
            print(f"  Staged for review: {staging_path}")
            print(f"  To merge: python annotation_pipeline.py merge {staging_path}")
    else:
        print(f"\n✓ No new types or theorems needed")

    # summary
    summary = annotation.get("summary", {})
    print(f"\n{'─'*60}")
    print(f"Summary:")
    print(f"  Steps: {summary.get('total_steps', '?')}")
    print(f"  Coverage: {summary.get('type_coverage', '?')}")
    print(f"  Types used: {summary.get('types_used', '?')}")
    print(f"  New types: {summary.get('new_types_introduced', [])}")
    if new_theorems:
        print(f"  New theorems: {[t['theorem_id'] for t in new_theorems]}")
    print(f"{'='*60}\n")


# ─── COMMAND: merge ─────────────────────────────────────────────────

def cmd_merge(args):
    """Merge staged types and theorems into the registry."""
    staged = load_json(args.staging_file)
    registry = load_json(REGISTRY_PATH)

    problem_id = staged.get("source_problem", "unknown")
    new_types = staged.get("types", [])
    new_theorems = staged.get("theorems", [])

    print(f"\nMerging from {problem_id}: "
          f"{len(new_types)} type(s), {len(new_theorems)} theorem(s)...")

    if new_types:
        registry = merge_types_into_registry(registry, new_types, problem_id)
    if new_theorems:
        registry = merge_theorems_into_registry(registry, new_theorems, problem_id)

    save_json(REGISTRY_PATH, registry)

    if args.cleanup:
        os.remove(args.staging_file)
        print(f"  Removed staging file: {args.staging_file}")

    print(f"\n✓ Registry updated. Run 'python generate_docs.py' to update docs.")


# ─── COMMAND: status ────────────────────────────────────────────────

def cmd_status(args):
    """Show current pipeline status."""
    registry = load_json(REGISTRY_PATH)
    types = registry["types"]
    theorems = registry.get("known_theorems", {})
    annotations = []
    ann_dir = Path(ANNOTATIONS_DIR)
    if ann_dir.exists():
        for f in sorted(ann_dir.glob("**/*.json")):
            if "_flow" not in f.name:
                try:
                    annotations.append(load_json(f))
                except json.JSONDecodeError:
                    pass

    staged_dir = Path(STAGING_DIR)
    staged_files = list(staged_dir.glob("*.json")) if staged_dir.exists() else []

    print(f"\n{'='*60}")
    print(f"MathTypes Pipeline Status")
    print(f"{'='*60}")
    print(f"Registry: {REGISTRY_PATH}")
    print(f"  Types: {len(types)} ({len(types) - 1} + InformalStep)")
    print(f"  Theorems: {len(theorems)}")
    print(f"  Categories: {len(registry.get('categories', {}))}")
    print()
    print(f"Annotations: {len(annotations)} problem(s)")
    total_steps = sum(a.get("summary", {}).get("total_steps", 0) for a in annotations)
    print(f"  Total steps: {total_steps}")
    all_types_used = set()
    for a in annotations:
        all_types_used.update(a.get("summary", {}).get("types_used", []))
    print(f"  Unique types exercised: {len(all_types_used)} / {len(types)}")

    all_theorems_used = set()
    for a in annotations:
        for step in a.get("solution_steps", []):
            if step.get("type_id") == "apply_theorem":
                inputs = step.get("inputs", {})
                if isinstance(inputs, dict):
                    theorem_name = inputs.get("theorem", "")
                    if theorem_name:
                        all_theorems_used.add(theorem_name)
    print(f"  Unique theorems exercised: {len(all_theorems_used)} / {len(theorems)}")

    unused_types = set(types.keys()) - all_types_used - {"informal_step"}
    if unused_types:
        print(f"  Unused types: {', '.join(sorted(unused_types))}")

    unused_theorems = set(theorems.keys()) - all_theorems_used
    if unused_theorems:
        print(f"  Unused theorems: {', '.join(sorted(unused_theorems))}")

    if staged_files:
        print(f"\nStaged (awaiting review): {len(staged_files)} file(s)")
        for sf in staged_files:
            data = load_json(sf)
            nt = len(data.get("types", []))
            nth = len(data.get("theorems", []))
            print(f"  {sf.name}: {nt} type(s), {nth} theorem(s) "
                  f"from {data.get('source_problem', '?')}")
    else:
        print(f"\nStaged: none")

    print(f"{'='*60}\n")


# ─── CLI ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="MathTypes Annotation Pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_prompt = subparsers.add_parser("prompt", help="Generate Gemini prompt")
    p_prompt.add_argument("problem_json", help="Path to problem JSON")
    p_prompt.add_argument("--out", help="Output file (default: stdout)")

    p_ingest = subparsers.add_parser("ingest", help="Process Gemini's output")
    p_ingest.add_argument("gemini_output", help="Path to Gemini's JSON output")
    p_ingest.add_argument("--auto-merge", action="store_true",
                          help="Auto-merge new types and theorems without staging")
    p_ingest.add_argument("--force", action="store_true",
                          help="Ingest despite validation issues")

    p_merge = subparsers.add_parser("merge", help="Merge staged types and theorems")
    p_merge.add_argument("staging_file", help="Path to staged JSON")
    p_merge.add_argument("--cleanup", action="store_true",
                         help="Remove staging file after merge")

    subparsers.add_parser("status", help="Show pipeline status")

    args = parser.parse_args()

    if args.command == "prompt":
        cmd_prompt(args)
    elif args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "merge":
        cmd_merge(args)
    elif args.command == "status":
        cmd_status(args)


if __name__ == "__main__":
    main()