"""
Registry Method Audit

Scans registry.json and reports:
  - All unique verify.method values
  - Which types use each method
  - Methods that exist in STRATEGY_TABLE vs missing
"""

import json
from collections import defaultdict

import os
REGISTRY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mathtypes_v0.2.0", "registry.json")

KNOWN_STRATEGIES = {
    'sympy_solve', 'sympy_subs', 'sympy_subs_eval', 'check_equivalence',
    'sympy_factor', 'sympy_poly_coeffs', 'sympy_coeff', 'sympy_equivalence',
    'dict_match', 'verify_multiple_choice', 'verify_equation_substitution',
    'verify_slope_and_intercept', 'theorem_lookup', 'none',
}

def main():
    with open(REGISTRY_PATH) as f:
        registry = json.load(f)

    types = registry.get("types", {})
    method_to_types = defaultdict(list)

    for type_id, typedef in types.items():
        method = typedef.get("verify", {}).get("method", "MISSING")
        method_to_types[method].append(type_id)

    print(f"Registry: {len(types)} types\n")
    print(f"{'Method':<35s} │ {'Count':>5s} │ {'Status':<10s} │ Types")
    print("─" * 100)

    for method in sorted(method_to_types.keys()):
        type_list = method_to_types[method]
        status = "✓ OK" if method in KNOWN_STRATEGIES else "✗ MISSING"
        types_str = ", ".join(sorted(type_list))
        if len(types_str) > 50:
            types_str = types_str[:47] + "..."
        print(f"{method:<35s} │ {len(type_list):>5d} │ {status:<10s} │ {types_str}")

    # summary
    all_methods = set(method_to_types.keys())
    missing = all_methods - KNOWN_STRATEGIES
    unused = KNOWN_STRATEGIES - all_methods

    print(f"\n{'═'*60}")
    print(f"  Unique methods in registry: {len(all_methods)}")
    print(f"  Covered by STRATEGY_TABLE:  {len(all_methods - missing)}")
    print(f"  Missing from STRATEGY_TABLE: {len(missing)}")
    if missing:
        for m in sorted(missing):
            used_by = ", ".join(method_to_types[m])
            print(f"    ✗ {m} (used by: {used_by})")
    print(f"  Unused strategies:           {len(unused)}")
    if unused:
        for m in sorted(unused):
            print(f"    ○ {m}")
    print(f"{'═'*60}")


if __name__ == "__main__":
    main()