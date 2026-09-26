"""Promotes a type staged in staging/needs_new_verify_method/ into the real
registry, once its requested verify method has actually been implemented.

This is deliberately a separate, explicit, developer-run step from the
GUI's normal accept/reject flow — accepting a NEEDS_NEW_METHOD proposal is
an engineering commitment (write and wire up a new verify_* function in
verifier.py), not a data review a human can approve from the review screen.
Doing it here keeps that distinction real: nothing merges into registry.json
with a dispatch-dead verify.method, ever.

Usage (from mathtypes_v0.2.0/):
    1. Implement verify_<something>(inputs, claimed_result, registry) in
       pipeline/verifier.py and add it to STRATEGY_TABLE.
    2. Add the method name to pipeline/validate.py's _KNOWN_VERIFY_METHODS.
    3. python -m pipeline.promote_verify_method <type_id> <new_method_name>
"""

from __future__ import annotations

import argparse
import sys

from . import config, registry_io, validate
from . import verifier as v1_verifier


def session_for(problem_id: str) -> str | None:
    """Which exam's registry a staged proposal belongs to.

    Before the 2026-09-16 per-exam split there was one registry and this
    question did not exist. After it, `registry_io.load_registry()` with no
    argument still means registry.json — JEE Advanced — so promoting a
    TMUA- or CSIR-sourced type silently merged it into the wrong exam's
    vocabulary. Nine of the thirteen entries sitting in staging when this was
    fixed came from other exams.
    """
    for book, key in config.BOOK_TO_SESSION.items():
        if book in problem_id:
            return key
    # Problem ids carry an exam SLUG, which is not the book name: the
    # `oxford_tmua` book produces `train_tmua_*`, `brazil_ita` produces
    # `train_ita_*`, and `cmi_entrance_msc_phd` produces `train_cmi_*`.
    slug_to_session = {
        "tmua": "oxford_tmua",
        "ita": "brazil_ita_ime",
        "ime": "brazil_ita_ime",
        "cmi": "cmi",
        "csir_net": "csir_net",
        "jee_adv": "jee_advanced",
        "jee_advanced": "jee_advanced",
    }
    body = problem_id[len("train_"):] if problem_id.startswith("train_") else problem_id
    # longest slug first, so `jee_advanced` is not shadowed by `jee_adv`
    for slug in sorted(slug_to_session, key=len, reverse=True):
        if body.startswith(slug + "_"):
            return slug_to_session[slug]
    return None


def promote(type_id: str, new_method_name: str, session: str | None = None,
            keep_staged: bool = False) -> None:
    staged_path = config.NEEDS_NEW_METHOD_STAGING_DIR / f"{type_id}.json"
    if not staged_path.exists():
        raise SystemExit(f"No staged proposal at {staged_path}")

    if new_method_name not in v1_verifier.STRATEGY_TABLE:
        raise SystemExit(
            f"'{new_method_name}' is not in pipeline/verifier.py's STRATEGY_TABLE yet. "
            f"Implement verify_{new_method_name}(...) and register it there first."
        )
    if new_method_name not in validate._KNOWN_VERIFY_METHODS:
        raise SystemExit(
            f"'{new_method_name}' is registered in STRATEGY_TABLE but not in "
            f"pipeline/validate.py's _KNOWN_VERIFY_METHODS — add it there too, "
            f"so future proposals can reference it without tripping structural validation."
        )

    staged = config.load_json(staged_path)
    type_proposal = staged["type_proposal"]
    if type_proposal["id"] != type_id:
        raise SystemExit(f"Staged file id mismatch: {type_proposal['id']!r} != {type_id!r}")

    type_proposal.setdefault("verify", {})["method"] = new_method_name

    key = session or session_for(staged["source_problem"])
    if key is None:
        raise SystemExit(
            f"Cannot tell which exam '{type_id}' belongs to from its source_problem "
            f"{staged['source_problem']!r}. Pass --session explicitly "
            f"(one of {sorted(config.SESSIONS)}).")
    if key not in config.SESSION_REGISTRY_PATHS:
        raise SystemExit(f"Unknown session {key!r}; expected one of {sorted(config.SESSIONS)}")
    path = config.SESSION_REGISTRY_PATHS[key]

    registry = registry_io.load_registry(path)
    if type_id in registry["types"]:
        raise SystemExit(f"'{type_id}' is already in {path.name} — nothing to promote.")

    registry = registry_io.merge_types_into_registry(
        registry, [type_proposal], staged["source_problem"])
    registry["registry_generation"] = registry.get("registry_generation", 0) + 1
    registry_io.save_registry(registry, path)

    if not keep_staged:
        staged_path.unlink()
    print(f"Promoted '{type_id}' -> {path.name} [{key}] (verify.method={new_method_name}). "
          f"Registry generation is now {registry['registry_generation']}.")
    print(f"{'Kept' if keep_staged else 'Removed'} {staged_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("type_id")
    ap.add_argument("new_method_name")
    ap.add_argument("--session", default=None,
                    help="target exam registry; inferred from source_problem when omitted")
    ap.add_argument("--keep-staged", action="store_true",
                    help="do not delete the staged file (for a type promoted into "
                         "more than one exam)")
    args = ap.parse_args()
    promote(args.type_id, args.new_method_name, args.session, args.keep_staged)


if __name__ == "__main__":
    main()
