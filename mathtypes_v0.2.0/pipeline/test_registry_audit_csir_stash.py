# -*- coding: utf-8 -*-
"""Round-trip test for the CSIR-NET audit's stash.

Run: python pipeline/test_registry_audit_csir_stash.py

`registry_stash.json` says entries can be restored by merging a stashed
`definition` back under `types` / `known_theorems`. That is a claim about a
recovery path nobody exercises until they need it, so it is tested here rather
than hoped for: pasting every stashed definition back onto the audited registry
must reproduce the pre-audit file entry for entry, and the restored registry
must reproduce the pre-audit verdicts on the saved corpus (69 PASS / 1 FAIL /
3 ERROR).

Unlike the Brazil precedent this runs BEFORE the apply as well as after. With no
backup on disk it builds both sides in memory from the live (still pre-audit)
registry, which is the state in which a reviewer most wants to know the way back
exists. After `--apply` it uses the backup and the batch actually written.
"""
import copy
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from pipeline import audit_registry_csir_v1 as audit  # noqa: E402
from pipeline import registry_io, verifier  # noqa: E402

REGISTRY = os.path.join(ROOT, 'registries', 'csir_net.json')
BACKUP = REGISTRY + '.bak.pre-audit-csir-v1'
SIDECAR = os.path.join(ROOT, 'registries', 'csir_net.stash.audit-csir-v1.json')
STASH = os.path.join(ROOT, 'registry_stash.json')
REGISTRY_REL = 'registries/csir_net.json'
BATCH_AUDIT = 'pipeline/audit_registry_csir_v1.py'

PRE_AUDIT_BASELINE = {'PASS': 69, 'FAIL': 1, 'ERROR': 3}


def load(path):
    with open(path, encoding='utf-8') as fh:
        return json.load(fh)


def sides():
    """(before, after, entries, source) -- from disk once applied, else in memory."""
    if os.path.exists(BACKUP):
        before = load(BACKUP)
        after = load(REGISTRY)
        if os.path.exists(SIDECAR):
            return before, after, load(SIDECAR), 'sidecar + backup on disk'
        batches = [b for b in load(STASH)['stashed']
                   if b.get('registry') == REGISTRY_REL and b.get('audit') == BATCH_AUDIT]
        assert len(batches) == 1, 'expected exactly one csir batch, found %d' % len(batches)
        return before, after, batches[0]['entries'], 'shared stash + backup on disk'
    before = registry_io.load_registry(REGISTRY)
    records = []
    after = audit.apply_plan(copy.deepcopy(before), records)
    return before, after, records, 'built in memory (the audit has not been applied yet)'


def replay(registry):
    counts = {'PASS': 0, 'FAIL': 0, 'ERROR': 0}
    pattern = os.path.join(ROOT, 'type_annotations', audit.ANNOTATION_SCOPE, '*.json')
    for path in sorted(glob.glob(pattern)):
        for step in (load(path).get('solution_steps') or []):
            if step.get('type_id') != 'apply_theorem':
                continue
            res, _ = verifier.verify_theorem_lookup(
                step.get('inputs') or {}, step.get('claimed_result'), registry)
            counts[{True: 'PASS', False: 'FAIL', None: 'ERROR'}[res]] += 1
    return counts


def main():
    before, after, entries, source = sides()
    print('source: %s' % source)
    print('%d entries stashed; %d -> %d theorems, %d -> %d types'
          % (len(entries), len(before['known_theorems']), len(after['known_theorems']),
             len(before.get('types', {})), len(after.get('types', {}))))
    failures = 0

    # 1. every stashed definition is the pre-audit entry, verbatim.
    #    One exception by design: absolute_value_of_negative_real is cited by a
    #    saved step and defined in NO registry, so there was nothing to stow --
    #    it is aliased, not stashed.
    stowed = {e['id'] for e in entries}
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

    # every entry the audit touched must be recoverable
    touched = {t for _s, pairs in audit.MERGE.items() for t, _w in pairs}
    touched |= set(audit.GENERALISE) | set(audit.DEMOTE)
    touched |= set(audit.REPAIR) | set(audit.REVERIFY_WHY)
    unstashed = sorted(t for t in touched if t in before['known_theorems'] and t not in stowed)
    if unstashed:
        failures += 1
        print('  XX touched but not stashed, so not recoverable: %s' % unstashed)
    print('2. every one of the %d touched entries that existed pre-audit is stashed'
          % len(touched & set(before['known_theorems'])))

    # 3. pasting them all back reproduces the pre-audit registry
    restored = copy.deepcopy(after)
    for e in entries:
        restored[e['namespace']][e['id']] = copy.deepcopy(e['definition'])
    for ns in ('known_theorems', 'types'):
        added = sorted(set(restored[ns]) - set(before.get(ns, {})))
        for key in added:
            del restored[ns][key]          # entries the audit created have nothing to restore
        missing = set(before.get(ns, {})) - set(restored[ns])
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
        print('3. %s: %d/%d entries identical after restore (dropped %d audit-added: %s)'
              % (ns, len(before[ns]) - len(drift), len(before[ns]), len(added), added))

    # 4. the restored registry BEHAVES like the pre-audit one. A definition that
    #    round-trips as JSON but not as a verdict is not a way back.
    restored.pop('theorem_demotions', None)
    got = replay(restored)
    if got != PRE_AUDIT_BASELINE:
        failures += 1
        print('  XX replay of the restored registry gave %s, expected %s'
              % (got, PRE_AUDIT_BASELINE))
    print('4. restored registry replays the saved corpus as %s (the pre-audit baseline)' % got)

    print('\n%s' % ('PASS' if failures == 0 else 'FAIL'))
    return 0 if failures == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
