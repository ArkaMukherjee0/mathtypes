"""Fix a `.state.json` whose `next_seq` counter is stranded too high after
manually deleting a faulty trailing record (its questions.jsonl line and
image) without also fixing the counter.

`seq` (and the `id` it names) is NOT meaningful continuity -- a gap there
just means a bad annotation was deleted, not a missing question. Only
`question_number` gaps matter (see coverage.py). This script only affects
what the NEXT saved record's `seq`/`id` will be; it never renumbers or
touches any existing record.

Usage:
    python resync_seq.py --paper cmi_2022
    python resync_seq.py --exam oxford_tmua
    python resync_seq.py                      # every paper with a .state.json
"""

import argparse

from papers import PAPERS, EXAMS
from storage import PaperStorage


def resync_paper(paper_key: str) -> None:
    paper = PAPERS[paper_key]
    storage = PaperStorage(paper.exam, paper_key)
    if not storage.state_path.exists():
        return
    state = storage.load_state()
    old, new = storage.resync_next_seq(state)
    storage.save_state(state)
    if old == new:
        print(f"{paper_key}: next_seq already correct ({old})")
    else:
        print(f"{paper_key}: next_seq {old} -> {new}")


def main():
    ap = argparse.ArgumentParser(description="Resync a paper's next_seq counter to match its questions.jsonl")
    ap.add_argument("--paper", choices=list(PAPERS.keys()), default=None)
    ap.add_argument("--exam", choices=EXAMS, default=None)
    args = ap.parse_args()

    if args.paper:
        keys = [args.paper]
    elif args.exam:
        keys = sorted(k for k in PAPERS if PAPERS[k].exam == args.exam)
    else:
        keys = sorted(PAPERS.keys(), key=lambda k: (PAPERS[k].exam, PAPERS[k].year, k))

    for key in keys:
        resync_paper(key)


if __name__ == "__main__":
    main()
