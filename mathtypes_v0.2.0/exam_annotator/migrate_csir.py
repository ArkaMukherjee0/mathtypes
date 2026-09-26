"""Phase 3b: fold the 480 existing CSIR-NET records (schema 1.0.0, produced
by csir_net_annotator/) into exam_annotator/'s lean schema 2.0.0 and nested
annotations/<exam>/<paper_key>/ layout, without re-annotating anything.

Field mapping:
    correct_marks         -> marks
    wrong_marks           -> negative_marks
    question_id (e.g. "704001", the exam-internal id)
                          -> external_question_id
    crops[].bbox_px        kept; bbox_pdf backfilled as bbox_px * 72/render_dpi
    crops[].doc            added, always "question"
    the other ~15 exam-software fields (option_shuffling, calculator,
    response_time, ...) and source_pdf (superseded by provenance.question_pdf)
                          -> dropped
    id, seq, image_filename -> kept EXACTLY as-is; image files are never
                               renamed, so old ids like "csir_net_2024_0001_en"
                               stay put.

Deliberately safer than a literal move: this COPIES csir_net_2024/ and
csir_net_2025/ into annotations/csir_net/<paper_key>/ (rewriting only
questions.jsonl there) and leaves the original flat directories untouched.
Once `coverage.py --exam csir_net` and `python -m csir_net_eval.aggregate`
both confirm the migrated copy is correct, the old flat directories can be
deleted by hand -- that's a separate, deliberate step, not part of this
script.

Usage:
    python migrate_csir.py --dry-run
    python migrate_csir.py --apply
"""

import argparse
import json
import shutil
from pathlib import Path

from papers import get_paper
from storage import file_sha256, now_iso

OLD_ROOT = Path(__file__).resolve().parent.parent / "annotations"
NEW_EXAM_DIR = OLD_ROOT / "csir_net"
OLD_PAPER_KEYS = ["csir_net_2024", "csir_net_2025"]

_DROPPED_FIELDS = [
    "option_shuffling", "display_question_number", "is_question_mandatory", "calculator",
    "response_time", "think_time", "minimum_instruction_time", "single_line_question_option",
    "option_orientation", "allowed_progression", "number_of_replay", "play_on_load",
    "control_enable", "replay_interval_seconds", "allow_volume_control", "source_pdf",
]


def _question_pdf_provenance(paper_key: str) -> dict:
    paper = get_paper(paper_key)
    import fitz
    doc = fitz.open(str(paper.question_pdf))
    page_count = doc.page_count
    doc.close()
    return {
        "path": f"datasets/csir_net_math_papers/{paper.question_pdf.name}",
        "sha256": file_sha256(paper.question_pdf),
        "bytes": paper.question_pdf.stat().st_size,
        "page_count": page_count,
    }


def migrate_record(old: dict, paper_key: str, provenance_question_pdf: dict) -> dict:
    render_dpi = old.get("render_dpi", 200)
    new_crops = []
    for c in old.get("crops", []):
        bbox_px = tuple(c["bbox_px"])
        bbox_pdf = tuple(round(v * 72.0 / render_dpi, 3) for v in bbox_px)
        new_crops.append({"doc": "question", "page": c["page"], "bbox_px": list(bbox_px), "bbox_pdf": list(bbox_pdf)})

    qtype = old.get("question_type", "MCQ")
    answer_format = "MultiLetter" if qtype == "MSQ" else ("SingleLetter" if qtype == "MCQ" else "None")

    return {
        "schema_version": "2.0.0",
        "id": old["id"], "seq": old["seq"],
        "exam": "csir_net", "paper": paper_key, "paper_title": old.get("paper_title", ""),
        "year": old.get("year", 0), "paper_label": "Mathematical Sciences",

        "question_number": str(old.get("question_number", "")),
        "question_type": qtype,
        "answer_format": answer_format,
        "is_proof": False,
        "correct_answer": old.get("correct_answer", ""),
        "answer_source": "bulk_key",
        "external_question_id": old.get("question_id"),
        "subject": "Mathematics", "topic": "",
        "marks": str(old.get("correct_marks", "")),
        "negative_marks": str(old.get("wrong_marks", "0")),
        "has_figure": False,
        "language": old.get("language", "English"),
        "notes": old.get("notes", ""),

        "image_filename": old["image_filename"],
        "image_path": f"annotations/csir_net/{paper_key}/images/{old['image_filename']}",
        "image_size": old.get("image_size", [0, 0]),
        "pages": old.get("pages", []),
        "num_crops": old.get("num_crops", len(new_crops)),
        "crops": new_crops,

        "solution_image_filename": None,
        "solution_source": "none",
        "solution_source_url": None,
        "solution_pages": [],
        "solution_crops": [],

        "provenance": {
            "render_dpi": render_dpi,
            "tool_version": "migrated-from-csir_net_annotator-1.0.0",
            "question_pdf": provenance_question_pdf,
            "solution_pdf": None,
        },
        "telemetry": {
            "session_id": None, "started_at": None, "finished_at": old.get("created_at"),
            "duration_s": None, "boxes_drawn": None, "crops_undone": None, "clears": None,
            "pages_visited": None, "zoom_at_save": None, "backfilled": True,
        },

        "annotator": old.get("annotator", ""),
        "created_at": old.get("created_at", ""),
    }


def _round_trip_ok(old_bbox_px, new_bbox_pdf, render_dpi) -> bool:
    back = [v * render_dpi / 72.0 for v in new_bbox_pdf]
    return all(abs(a - b) <= 1.0 for a, b in zip(old_bbox_px, back))


def migrate_paper(paper_key: str, apply: bool) -> dict:
    old_dir = OLD_ROOT / paper_key
    old_jsonl = old_dir / "questions.jsonl"
    new_dir = NEW_EXAM_DIR / paper_key

    if not old_jsonl.exists():
        return {"paper_key": paper_key, "error": f"not found: {old_jsonl}"}

    old_records = []
    with open(old_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                old_records.append(json.loads(line))

    provenance_question_pdf = _question_pdf_provenance(paper_key)
    new_records = [migrate_record(r, paper_key, provenance_question_pdf) for r in old_records]

    round_trip_failures = []
    for old, new in zip(old_records, new_records):
        dpi = old.get("render_dpi", 200)
        for oc, nc in zip(old.get("crops", []), new["crops"]):
            if not _round_trip_ok(oc["bbox_px"], nc["bbox_pdf"], dpi):
                round_trip_failures.append(new["id"])

    report = {
        "paper_key": paper_key,
        "old_record_count": len(old_records),
        "new_record_count": len(new_records),
        "counts_match": len(old_records) == len(new_records),
        "round_trip_failures": round_trip_failures,
        "old_dir": str(old_dir), "new_dir": str(new_dir),
    }

    if not apply:
        return report

    new_dir.mkdir(parents=True, exist_ok=True)
    new_images_dir = new_dir / "images"
    if not new_images_dir.exists():
        shutil.copytree(old_dir / "images", new_images_dir)

    backup_path = new_dir / "questions.v1.jsonl.bak"
    if not backup_path.exists():
        shutil.copy2(old_jsonl, backup_path)

    new_jsonl = new_dir / "questions.jsonl"
    with open(new_jsonl, "w", encoding="utf-8") as f:
        for rec in new_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # every image_path must resolve relative to mathtypes_v0.2.0/
    base_dir = Path(__file__).resolve().parent.parent
    missing_images = [r["id"] for r in new_records if not (base_dir / r["image_path"]).exists()]
    report["missing_images_after_copy"] = missing_images
    report["migrated_at"] = now_iso()
    return report


def main():
    ap = argparse.ArgumentParser(description="Migrate CSIR-NET records from schema 1.0.0 to 2.0.0")
    ap.add_argument("--apply", action="store_true", help="actually write the migrated copy (default: dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="explicit no-op -- this is the default; kept for symmetry with --apply")
    args = ap.parse_args()
    apply = args.apply and not args.dry_run

    print(f"Mode: {'APPLY' if apply else 'DRY-RUN (pass --apply to write)'}\n")
    reports = [migrate_paper(pk, apply) for pk in OLD_PAPER_KEYS]

    total_old = total_new = 0
    any_problem = False
    for r in reports:
        if "error" in r:
            print(f"{r['paper_key']}: ERROR -- {r['error']}")
            any_problem = True
            continue
        total_old += r["old_record_count"]
        total_new += r["new_record_count"]
        status = "OK" if r["counts_match"] and not r["round_trip_failures"] else "PROBLEM"
        if status == "PROBLEM":
            any_problem = True
        print(f"{r['paper_key']}: {r['old_record_count']} -> {r['new_record_count']} record(s)  [{status}]")
        print(f"    old: {r['old_dir']}")
        print(f"    new: {r['new_dir']}")
        if r["round_trip_failures"]:
            print(f"    bbox_pdf round-trip FAILED for: {r['round_trip_failures']}")
        if apply and r.get("missing_images_after_copy"):
            any_problem = True
            print(f"    MISSING images after copy: {r['missing_images_after_copy']}")

    print(f"\nTotal: {total_old} old record(s) -> {total_new} new record(s) "
          f"({'match' if total_old == total_new else 'MISMATCH'})")
    if apply:
        print(f"\nMigrated copy written under {NEW_EXAM_DIR}. Original flat directories under "
              f"{OLD_ROOT} were left untouched -- delete them by hand once "
              f"`python coverage.py --exam csir_net` and "
              f"`python -m csir_net_eval.aggregate` both look right.")
    if any_problem:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
