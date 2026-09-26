# -*- coding: utf-8 -*-
"""Round-trip test for the 2026-09-17 brazil_ita_ime audit's stash.

Run: python pipeline/test_registry_audit_brazil_stash.py

`registry_stash.json` says entries can be restored by merging a stashed
`definition` back under `types` / `known_theorems`. That is a claim about a
recovery path nobody exercises until they need it, so it is tested here rather
than hoped for: pasting every stashed definition back onto the audited registry
must reproduce the pre-audit file entry for entry, and the restored registry
must reproduce the pre-audit verdicts on the saved corpus (61 PASS / 2 ERROR).

Requires the pre-audit backup the audit script's run left beside the registry.
"""
import copy
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import verifier  # noqa: E402

REGISTRY = os.path.join(ROOT, 'registries', 'brazil_ita_ime.json')
STASH = os.path.join(ROOT, 'registry_stash.json')
REGISTRY_REL = 'registries/brazil_ita_ime.json'
BATCH_AUDIT = 'pipeline/audit_registry_brazil_v1.py'

# What the registry verified before the audit, measured on the backup.
PRE_AUDIT_BASELINE = {'PASS': 61, 'FAIL': 0, 'ERROR': 2}


def newest_backup():
    """The pre-audit copy. Backups are named <registry>.bak.<epoch>."""
    cands = sorted(glob.glob(REGISTRY + '.bak.*'))
    for path in reversed(cands):
        try:
            reg = json.load(open(path, encoding='utf-8'))
        except Exception:
            continue
        if reg.get('registry_generation') == 21 and len(reg.get('known_theorems', {})) == 34:
            return path, reg
    return None, None


def replay(registry):
    counts = {'PASS': 0, 'FAIL': 0, 'ERROR': 0}
    for path in sorted(glob.glob(os.path.join(ROOT, 'type_annotations', 'brazil_*', '*.json'))):
        for step in (json.load(open(path, encoding='utf-8')).get('solution_steps') or []):
            if step.get('type_id') != 'apply_theorem':
                continue
            ok, _ = verifier.verify_theorem_lookup(
                step.get('inputs') or {}, step.get('claimed_result'), registry)
            counts[{True: 'PASS', False: 'FAIL', None: 'ERROR'}[ok]] += 1
    return counts


def main():
    backup_path, before = newest_backup()
    if before is None:
        print('SKIP: no pre-audit backup (generation 21, 34 theorems) beside the registry')
        return 0
    print('pre-audit backup: %s' % os.path.basename(backup_path))

    after = json.load(open(REGISTRY, encoding='utf-8'))
    stash = json.load(open(STASH, encoding='utf-8'))
    batches = [b for b in stash['stashed']
               if b.get('registry') == REGISTRY_REL and b.get('audit') == BATCH_AUDIT]
    assert len(batches) == 1, 'expected exactly one brazil batch, found %d' % len(batches)
    batch = batches[0]
    entries = batch['entries']
    print('batch: %s / gen_before=%s / %d entries'
          % (batch['date'], batch['registry_generation_before'], len(entries)))

    failures = 0

    # 1. every stashed definition is the pre-audit entry, verbatim
    for e in entries:
        src = before[e['namespace']].get(e['id'])
        if src is None:
            failures += 1
            print('  XX %s was not in the pre-audit registry at all' % e['id'])
            continue
        if json.dumps(src, sort_keys=True) != json.dumps(e['definition'], sort_keys=True):
            failures += 1
            print('  XX %s: the stashed definition is not the pre-audit entry' % e['id'])
    print('1. %d/%d stashed definitions are verbatim' % (len(entries) - failures, len(entries)))

    # 2. pasting them all back reproduces the pre-audit registry
    restored = copy.deepcopy(after)
    for e in entries:
        restored[e['namespace']][e['id']] = copy.deepcopy(e['definition'])
    for ns in ('known_theorems', 'types'):
        added = sorted(set(restored[ns]) - set(before[ns]))
        for key in added:
            del restored[ns][key]          # entries the audit created have nothing to restore
        missing = set(before[ns]) - set(restored[ns])
        if missing:
            failures += 1
            print('  XX %s: not restored: %s' % (ns, sorted(missing)))
            continue
        drift = [k for k in before[ns]
                 if json.dumps(restored[ns][k], sort_keys=True)
                 != json.dumps(before[ns][k], sort_keys=True)]
        if drift:
            failures += 1
            print('  XX %s: did not round-trip: %s' % (ns, drift))
        print('2. %s: %d/%d entries identical after restore (dropped %d audit-added: %s)'
              % (ns, len(before[ns]) - len(drift), len(before[ns]), len(added), added))

    # 3. the restored registry behaves like the pre-audit one
    got = replay(restored)
    if got != PRE_AUDIT_BASELINE:
        failures += 1
        print('  XX replay of the restored registry gave %s, expected %s' % (got, PRE_AUDIT_BASELINE))
    print('3. restored registry replays the saved corpus as %s (the pre-audit baseline)' % got)

    print('\n%s' % ('PASS' if failures == 0 else 'FAIL'))
    return 0 if failures == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
