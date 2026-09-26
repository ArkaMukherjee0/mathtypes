"""Phase 4: coverage / QA report.

Run after finishing (or resuming) each paper. This is what turns "detailed
telemetry" into an actual guarantee against redoing annotation work: it
surfaces gaps, likely-rushed records, and source PDFs that changed under
you, without re-opening every PDF by hand.

Usage:
    python coverage.py                       # every paper with any records
    python coverage.py --split train         # training papers only
    python coverage.py --exam oxford_tmua
    python coverage.py --paper cmi_2022
"""

import argparse
from collections import Counter

from papers import PAPERS, EXAMS, SPLITS
from storage import PaperStorage, file_sha256

SMALL_BBOX_AREA_PX = 3000       # a question box this small (at 200dpi) is almost certainly a mis-drag
RUSHED_DURATION_S = 5.0
RUSHED_UNDO_COUNT = 3


def _bbox_area(bbox_px) -> int:
    x0, y0, x1, y1 = bbox_px
    return abs(x1 - x0) * abs(y1 - y0)


def _outside(page_1idx, page_range) -> bool:
    """True when a 1-indexed page falls outside a declared (first, last)
    inclusive span. Always False when no span is declared."""
    if not page_range:
        return False
    first, last = page_range
    return not (first <= page_1idx <= last)


def check_paper(paper_key: str) -> dict:
    # Deliberately PAPERS[...] rather than get_paper(): get_paper raises on a
    # missing source PDF, which would abort the whole sweep at the first gap.
    # A QA report is most useful when something is wrong, so a missing source
    # is reported as a finding against records that already exist.
    paper = PAPERS[paper_key]
    storage = PaperStorage(paper.exam, paper_key, paper.split)
    records = list(storage.iter_records())

    # If this paper has neither a solution PDF nor a clipboard source
    # (solution_source_url), solutions were never expected to be
    # collectible for it -- flagging every single record as "missing
    # solution" would just be noise, so that case is summarized as a count
    # rather than listed per-record.
    solutions_expected = bool(paper.solution_pdf) or bool(paper.solution_source_url)

    report = {
        "paper": paper_key, "exam": paper.exam, "split": paper.split, "n_records": len(records),
        "duplicate_question_numbers": [], "gaps_in_question_numbers": [],
        "missing_answer_non_proof": [], "no_solution_crop": [],
        "no_solution_crop_count": 0, "solutions_expected": solutions_expected,
        "rushed": [], "tiny_bbox": [], "stale_source_pdf": [],
        "crop_outside_page_range": [], "missing_source_pdf": [],
    }
    for role, path in (("question_pdf", paper.question_pdf),
                        ("solution_pdf", paper.solution_pdf),
                        ("answer_key_pdf", paper.answer_key_pdf)):
        if path is not None and not path.exists():
            report["missing_source_pdf"].append(f"{role}: {path}")
    if not records:
        return report

    # Keyed on (question_number, language) rather than question_number alone
    # -- a bilingual paper (CSIR-NET) legitimately has one record per
    # language for the same question_number, which is not a duplicate.
    qnum_lang_counts = Counter((r.get("question_number", ""), r.get("language", "")) for r in records)
    report["duplicate_question_numbers"] = sorted(
        f"{q} ({lang})" for (q, lang), c in qnum_lang_counts.items() if c > 1 and q != ""
    )

    numeric_qnums = sorted({int(q) for q, _lang in qnum_lang_counts if str(q).isdigit()})
    if numeric_qnums:
        full_range = set(range(numeric_qnums[0], numeric_qnums[-1] + 1))
        report["gaps_in_question_numbers"] = sorted(full_range - set(numeric_qnums))

    for r in records:
        rid = r.get("id", "?")
        if not r.get("is_proof") and not r.get("correct_answer"):
            report["missing_answer_non_proof"].append(rid)
        if not r.get("solution_image_filename"):
            report["no_solution_crop_count"] += 1
            if solutions_expected:
                report["no_solution_crop"].append(rid)

        telem = r.get("telemetry") or {}
        duration = telem.get("duration_s")
        undone = telem.get("crops_undone")
        if duration is not None and duration < RUSHED_DURATION_S:
            report["rushed"].append((rid, "duration", duration))
        if undone is not None and undone > RUSHED_UNDO_COUNT:
            report["rushed"].append((rid, "undo_count", undone))

        for c in r.get("crops", []) + r.get("solution_crops", []):
            if _bbox_area(c["bbox_px"]) < SMALL_BBOX_AREA_PX:
                report["tiny_bbox"].append((rid, c["doc"], c["page"], c["bbox_px"]))

        # Papers whose questions and solutions share one PDF (the CSIR-NET
        # training transcriptions) can only go wrong one way that the other
        # checks miss: a crop taken from the wrong half of the file. The app
        # clamps navigation, but a record annotated before a range was
        # declared -- or under a range since corrected -- would slip through.
        for c in r.get("crops", []):
            if _outside(c["page"], paper.question_page_range):
                report["crop_outside_page_range"].append((rid, "question", c["page"]))
        for c in r.get("solution_crops", []):
            if _outside(c["page"], paper.solution_page_range):
                report["crop_outside_page_range"].append((rid, "solution", c["page"]))

        prov = r.get("provenance") or {}
        for doc_key, pdf_path in (("question_pdf", paper.question_pdf), ("solution_pdf", paper.solution_pdf)):
            pdf_prov = prov.get(doc_key)
            if not pdf_prov or not pdf_prov.get("sha256") or pdf_path is None or not pdf_path.exists():
                continue
            if file_sha256(pdf_path) != pdf_prov["sha256"]:
                report["stale_source_pdf"].append((rid, doc_key))

    return report


def print_report(report: dict) -> None:
    n = report["n_records"]
    print(f"\n=== {report['paper']}  ({report['exam']}, {report['split']}) -- {n} record(s) ===")
    if n == 0:
        print("  (no records yet)")
        return

    def _line(label, items, limit=15):
        if not items:
            return
        shown = items[:limit]
        more = f"  (+{len(items) - limit} more)" if len(items) > limit else ""
        print(f"  {label}: {shown}{more}")

    _line("duplicate question numbers", report["duplicate_question_numbers"])
    _line("gaps in question numbers", report["gaps_in_question_numbers"])
    _line("non-proof, missing correct_answer", report["missing_answer_non_proof"])
    if report["solutions_expected"]:
        _line("no solution crop captured", report["no_solution_crop"])
    elif report["no_solution_crop_count"]:
        print(f"  no solution crop captured: {report['no_solution_crop_count']}/{n} "
              f"(expected -- this paper has no solution PDF and no clipboard source configured)")
    _line("rushed (duration<5s or >3 undos)", report["rushed"])
    _line("implausibly small bbox", report["tiny_bbox"])
    _line("source PDF changed since annotation (sha256 mismatch)", report["stale_source_pdf"])
    _line("crop taken outside the declared page span", report["crop_outside_page_range"])
    if report["missing_source_pdf"]:
        # Not a defect in the records themselves: the PNGs and bboxes stand,
        # but the sha256 staleness check above cannot run and the crops can no
        # longer be re-rendered at another DPI until the PDF is restored.
        _line("source PDF no longer on disk (records intact; re-crop blocked)",
              report["missing_source_pdf"])

    if not any(report[k] for k in (
        "duplicate_question_numbers", "gaps_in_question_numbers", "missing_answer_non_proof",
        "no_solution_crop", "rushed", "tiny_bbox", "stale_source_pdf",
        "crop_outside_page_range", "missing_source_pdf",
    )):
        print("  clean -- no issues found.")


def main():
    ap = argparse.ArgumentParser(description="Coverage / QA report for exam_annotator output")
    ap.add_argument("--exam", choices=EXAMS, default=None)
    ap.add_argument("--paper", choices=list(PAPERS.keys()), default=None)
    ap.add_argument("--split", choices=list(SPLITS), default=None,
                    help="Only report on one split (default: both)")
    args = ap.parse_args()

    if args.paper:
        keys = [args.paper]
    elif args.exam:
        keys = sorted(k for k in PAPERS if PAPERS[k].exam == args.exam)
    else:
        keys = sorted(PAPERS.keys(), key=lambda k: (PAPERS[k].split, PAPERS[k].exam, PAPERS[k].year, k))
    if args.split:
        keys = [k for k in keys if PAPERS[k].split == args.split]

    total_records = 0
    total_issues = 0
    for key in keys:
        report = check_paper(key)
        if report["n_records"] == 0 and not args.paper:
            continue  # skip untouched papers in the "everything" view
        print_report(report)
        total_records += report["n_records"]
        total_issues += sum(
            len(report[k]) for k in (
                "duplicate_question_numbers", "gaps_in_question_numbers", "missing_answer_non_proof",
                "no_solution_crop", "rushed", "tiny_bbox", "stale_source_pdf",
                "crop_outside_page_range", "missing_source_pdf",
            )
        )

    print(f"\n{'=' * 78}\nTotal: {total_records} record(s) across {len(keys)} paper(s) checked, "
          f"{total_issues} flagged issue(s).")


if __name__ == "__main__":
    main()
