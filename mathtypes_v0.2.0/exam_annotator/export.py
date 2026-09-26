"""Phase 5: export annotated records into a manifest the existing generic
eval runners (eval/jee-adv-evals/, eval/sat-evals/) can be pointed at.

Writes, under datasets/:
    exam_eval_manifest.jsonl       -- every record, full fields
    exam_eval_manifest.csv         -- every record, flat columns
    exam_eval_manifest_nonproof.csv -- is_proof == false: gradeable now via
                                       the existing \\boxed{} regex path
    exam_eval_manifest_proof.csv   -- is_proof == true: the seed corpus for
                                       the step-checkable proof work; collected
                                       and exported here, not scored yet

The training split exports alongside it as exam_train_manifest.* -- the
corpus the MathTypes type registry is built FROM, kept in separate files so
it can never be graded as if it were held-out.

Usage:
    python export.py                     # eval split (default)
    python export.py --split train
    python export.py --exam oxford_tmua
"""

import argparse
import csv
import json
from pathlib import Path

from papers import PAPERS, EXAMS, SPLITS
from storage import PaperStorage

DATASETS_DIR = Path(__file__).resolve().parent.parent.parent / "datasets"
BASE_DIR = Path(__file__).resolve().parent.parent  # mathtypes_v0.2.0/

CSV_COLUMNS = [
    "id", "split", "exam", "paper", "year", "paper_label", "question_number",
    "question_type", "answer_format", "is_proof", "correct_answer", "answer_source",
    "subject", "topic", "marks", "negative_marks", "language", "has_figure",
    "image_filename", "image_path", "solution_image_filename", "solution_source",
]


def load_all_records(exam_filter=None, split="eval") -> list:
    records = []
    for key, paper in PAPERS.items():
        if paper.split != split:
            continue
        if exam_filter and paper.exam != exam_filter:
            continue
        storage = PaperStorage(paper.exam, key, paper.split)
        for rec in storage.iter_records():
            image_path = BASE_DIR / rec["image_path"]
            if not image_path.exists():
                continue  # guards against a moved/deleted image with a dangling record
            records.append(rec)
    return records


def write_jsonl(path: Path, records: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_csv(path: Path, records: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            writer.writerow(rec)


def main():
    ap = argparse.ArgumentParser(description="Export annotated records into a manifest")
    ap.add_argument("--exam", choices=EXAMS, default=None)
    # Defaults to "eval" rather than "everything": with the training papers in
    # the same PAPERS dict, an all-splits default would quietly sweep training
    # records into the eval manifest -- the exact contamination the split
    # exists to prevent. One split per manifest, always.
    ap.add_argument("--split", choices=list(SPLITS), default="eval",
                    help="Which split to export (default: eval)")
    args = ap.parse_args()

    records = load_all_records(args.exam, args.split)
    non_proof = [r for r in records if not r.get("is_proof")]
    proof = [r for r in records if r.get("is_proof")]

    stem = "exam_eval_manifest" if args.split == "eval" else "exam_train_manifest"
    write_jsonl(DATASETS_DIR / f"{stem}.jsonl", records)
    write_csv(DATASETS_DIR / f"{stem}.csv", records)
    write_csv(DATASETS_DIR / f"{stem}_nonproof.csv", non_proof)
    write_csv(DATASETS_DIR / f"{stem}_proof.csv", proof)

    print(f"Exported {len(records)} {args.split} record(s): {len(non_proof)} non-proof "
          f"(gradeable now), {len(proof)} proof/\"show that\" (held aside).")
    by_exam: dict = {}
    for r in records:
        by_exam[r["exam"]] = by_exam.get(r["exam"], 0) + 1
    for exam, n in sorted(by_exam.items()):
        print(f"  {exam:24s} {n}")
    print(f"\nWrote:\n  {DATASETS_DIR / (stem + '.jsonl')}\n  {DATASETS_DIR / (stem + '.csv')}\n"
          f"  {DATASETS_DIR / (stem + '_nonproof.csv')}\n  {DATASETS_DIR / (stem + '_proof.csv')}")


if __name__ == "__main__":
    main()
