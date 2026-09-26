"""Phase 0: verify every PDF path declared in papers.py resolves, and print
enough content signal (page count + page-1 text) to eyeball-confirm the
year/paper mapping before any annotation happens.

The Brazilian filenames are unreliable enough (no year on one gabarito, a
stray space in another filename, a near-duplicate pair that existed until
recently) that annotating against a wrong mapping is exactly the kind of
redo this whole tool is meant to prevent. Run this first:

    python verify_registry.py
    python verify_registry.py --split train
    python verify_registry.py --exam brazil_ime
    python verify_registry.py --full-text        # print full page-1 text, not just a preview
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import fitz  # PyMuPDF

from papers import PAPERS, EXAMS, SPLITS

# Page-1 text from these PDFs is full of accented Portuguese and stray
# Unicode (minus signs, etc.) that the default Windows console codepage
# (cp1252) can't encode -- never crash the verifier over a print statement.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

OUT_PATH = Path(__file__).resolve().parent / "registry_verified.json"
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

_LARGE_FILE_WARN_BYTES = 5 * 1024 * 1024  # flag PDFs unusually large for their family (likely a scan)


def _preview(info) -> str:
    """Page-1 preview for a Phase-0 call-out, tolerant of a PDF that is
    missing or unreadable (inspect_pdf omits the key in those cases)."""
    if not info:
        return "(not in this run)"
    if not info.get("exists"):
        return f"(MISSING: {info.get('path', '?')})"
    if info.get("error"):
        return f"(UNREADABLE: {info['error']})"
    return repr(info.get("page1_text_preview", ""))


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(_REPO_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_pdf(path: Path, text_chars: int) -> dict:
    if not path.exists():
        return {"path": _rel(path), "exists": False}
    size = path.stat().st_size
    try:
        doc = fitz.open(str(path))
        page_count = doc.page_count
        page1_text = doc[0].get_text() if page_count > 0 else ""
        doc.close()
        error = None
    except Exception as e:  # corrupt/unreadable PDF -- report, don't crash the whole run
        page_count = None
        page1_text = ""
        error = f"{type(e).__name__}: {e}"
    return {
        "path": _rel(path),
        "exists": True,
        "sha256": _sha256(path),
        "bytes": size,
        "page_count": page_count,
        "page1_text_preview": page1_text[:text_chars].replace("\n", " ").strip(),
        "error": error,
    }


def main():
    ap = argparse.ArgumentParser(description="Verify the exam_annotator paper registry")
    ap.add_argument("--exam", choices=EXAMS, default=None)
    ap.add_argument("--split", choices=list(SPLITS), default=None,
                    help="Only verify one split (default: both)")
    ap.add_argument("--full-text", action="store_true", help="print full page-1 text instead of a preview")
    args = ap.parse_args()

    text_chars = 100_000 if args.full_text else 220

    keys = sorted(PAPERS.keys(), key=lambda k: (PAPERS[k].split, PAPERS[k].exam, PAPERS[k].year, k))
    if args.exam:
        keys = [k for k in keys if PAPERS[k].exam == args.exam]
    if args.split:
        keys = [k for k in keys if PAPERS[k].split == args.split]

    results = {}
    missing = []
    unreadable = []
    seen_hashes: "dict[str, str]" = {}  # sha256 -> first path.key that had it, to flag unexpected duplicates
    dup_flags = []

    bad_ranges = []

    for key in keys:
        p = PAPERS[key]
        print(f"\n=== {key}  [{p.split}, {p.exam}, {p.year}, {p.paper_label}] ===")
        print(f"  title: {p.title}")

        entry = {"split": p.split}
        for role, path in (("question_pdf", p.question_pdf), ("solution_pdf", p.solution_pdf),
                            ("answer_key_pdf", p.answer_key_pdf)):
            if path is None:
                print(f"  {role:16s} (none)")
                entry[role] = None
                continue
            info = inspect_pdf(path, text_chars)
            entry[role] = info
            if not info["exists"]:
                missing.append((key, role, str(path)))
                print(f"  {role:16s} MISSING: {path}")
                continue
            if info["error"]:
                unreadable.append((key, role, info["error"]))
                print(f"  {role:16s} UNREADABLE: {info['error']}")
                continue
            flag = ""
            if info["bytes"] > _LARGE_FILE_WARN_BYTES:
                flag = "  <-- unusually large, verify it's expected (likely a scan)"
            print(f"  {role:16s} {info['page_count']:>3}p  {info['bytes']:>10,}B  "
                  f"sha256={info['sha256'][:12]}  {Path(info['path']).name}{flag}")
            print(f"  {'':16s} page1: {info['page1_text_preview']!r}")

            h = info["sha256"]
            if role == "question_pdf":
                if h in seen_hashes and seen_hashes[h] != key:
                    dup_flags.append((key, seen_hashes[h], h[:12]))
                seen_hashes[h] = key

        # Page spans are only meaningful against the real page count, so they
        # are checked here rather than at import time in papers.py.
        for role, span in (("question_page_range", p.question_page_range),
                            ("solution_page_range", p.solution_page_range)):
            if not span:
                continue
            pdf_info = entry.get("question_pdf" if role.startswith("question") else "solution_pdf") or {}
            count = pdf_info.get("page_count")
            first, last = span
            print(f"  {role:16s} pages {first}-{last}"
                  + (f" of {count}" if count else " (page count unknown)"))
            if first < 1 or first > last or (count and last > count):
                bad_ranges.append((key, role, span, count))
        if p.question_page_range and p.solution_page_range:
            (qf, ql), (sf, sl) = p.question_page_range, p.solution_page_range
            overlaps = qf <= sl and sf <= ql
            if overlaps and p.interleaved_solutions:
                # Expected: one booklet printing each question with its own
                # solution underneath, so both panes read the same span.
                print(f"  {'interleaved':16s} question and solution share pages "
                      f"{qf}-{ql} (each question is followed by its own solution)")
            elif overlaps:
                bad_ranges.append((key, "overlapping question/solution spans",
                                    (p.question_page_range, p.solution_page_range), None))

        results[key] = entry

    print("\n" + "=" * 78)
    print(f"Checked {len(keys)} paper unit(s).")
    if missing:
        print(f"\nMISSING files ({len(missing)}):")
        for key, role, path in missing:
            print(f"  {key} / {role}: {path}")
    if unreadable:
        print(f"\nUNREADABLE files ({len(unreadable)}):")
        for key, role, err in unreadable:
            print(f"  {key} / {role}: {err}")
    if dup_flags:
        print(f"\nDUPLICATE question_pdf content detected ({len(dup_flags)}) -- confirm this is intentional:")
        for key, other_key, h in dup_flags:
            print(f"  {key} shares sha256 {h}... with {other_key}")
    if bad_ranges:
        print(f"\nINVALID page ranges ({len(bad_ranges)}):")
        for key, role, span, count in bad_ranges:
            print(f"  {key} / {role}: {span}" + (f" (PDF has {count} pages)" if count else ""))
    if not missing and not unreadable and not dup_flags and not bad_ranges:
        print("No missing files, no unreadable PDFs, no unexpected question_pdf duplicates, "
              "no invalid page ranges.")

    # Phase-0 call-outs specific to the known Brazilian-filename ambiguities.
    print("\n--- Phase 0 specific checks ---")
    if "ime_2024_25_objetiva" in results:
        info = results["ime_2024_25_objetiva"]["question_pdf"]
        print("ime_2024_25_objetiva question_pdf (CFG_Objetiva_24_25_question_paper.pdf):")
        print(f"  page1 text -> {_preview(info)}")
        print("  expect this to say 2024/2025 -- it has NO matching answer key in this registry (see"
              " IME_ORPHAN_ANSWER_KEYS in papers.py: the only collected key for this vintage prints"
              " VESTIBULAR 2023-2024, i.e. it belongs to the missing 2023/24 objetiva paper, not this one).")

    if "ime_2023_24_discursiva" in results:
        info = results["ime_2023_24_discursiva"]["question_pdf"]
        print("\nime_2023_24_discursiva question_pdf (CFG_Matematica_Discursiva_24.pdf, filename suffix "
              "\"_24\" is ambiguous between 2023/24 and 2024/25):")
        print(f"  page1 text -> {_preview(info)}")
        print("  expect this to say 2023/2024 -- confirms it is NOT the 2024/25 discursiva paper "
              "(there is no 2024/25 discursiva paper in this download at all).")

    if "ime_2021_22_objetiva" in results:
        info = results["ime_2021_22_objetiva"]["question_pdf"]
        print(f"\nime_2021_22_objetiva question_pdf (CFG1fase2021_question _paper.pdf, note the stray space):")
        print(f"  page1 text -> {_preview(info)}")

    h_2019 = results.get("ime_2019_20_discursiva", {}).get("question_pdf", {}).get("sha256")
    h_2020 = results.get("ime_2020_21_discursiva", {}).get("question_pdf", {}).get("sha256")
    if h_2019 and h_2020:
        if h_2019 == h_2020:
            print("\n!! ime_2019_20_discursiva and ime_2020_21_discursiva are STILL byte-identical "
                  "(sha256 match) -- the duplicate is not fixed.")
        else:
            print("\nime_2019_20_discursiva vs ime_2020_21_discursiva: hashes differ "
                  f"({h_2019[:12]} vs {h_2020[:12]}) -- duplicate confirmed fixed.")

    ita_2026 = results.get("ita_2026_fase1", {}).get("question_pdf", {})
    if ita_2026.get("bytes"):
        print(f"\nita_2026_fase1 question_pdf size: {ita_2026['bytes']:,} bytes "
              f"({'flagged as unusually large above -- likely a scan' if ita_2026['bytes'] > _LARGE_FILE_WARN_BYTES else 'normal'}).")

    ime_keys = [k for k in keys if PAPERS[k].exam == "brazil_ime"]
    if ime_keys:
        by_split = sorted({PAPERS[k].split for k in ime_keys})
        print(f"\nIME cycles present in this run ({'+'.join(by_split)}): "
              f"{_IME_CYCLE_LABELS({k: PAPERS[k] for k in ime_keys})}")
        if any(PAPERS[k].split == "eval" for k in ime_keys):
            print("Note (eval): 2023/24 and 2024/25 are each missing one half (see papers.py's "
                  "_IME_CYCLES comment) -- 2023/24 has no objetiva question paper (only an orphaned "
                  "key), 2024/25 has no discursiva paper and no objetiva key.")
        if any(PAPERS[k].split == "train" for k in ime_keys):
            print("Note (train): all six training cycles are complete -- objetiva question paper, "
                  "objetiva answer key, and discursiva math paper for each.")

    # A split-scoped run writes its own file, so verifying the training
    # registry never clobbers the eval registry's verification record.
    out_path = OUT_PATH if not args.split else OUT_PATH.with_name(f"registry_verified_{args.split}.json")
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {out_path}")

    if missing or unreadable or bad_ranges:
        raise SystemExit(1)


def _IME_CYCLE_LABELS(papers):
    """Cycle labels ("2019/20", ...) for the IME papers in `papers`. Keyed on
    the exam rather than an "ime_" key prefix, since training keys carry a
    "train_" prefix and would otherwise be silently skipped."""
    cycles = sorted({
        papers[k].title.split(" -- ")[0].replace("IME ", "").replace(" (train)", "")
        for k in papers if papers[k].exam == "brazil_ime"
    })
    return cycles


if __name__ == "__main__":
    main()
