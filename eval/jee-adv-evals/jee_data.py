"""
JEE Advanced Data Loader

Shared module for all JEE Advanced eval scripts.
Handles CSV joining, image-path resolution, section-instruction lookup,
answer scoring (MCQ-Single, MCQ-Multiple, Numerical, Matching).

Run directly for self-test:
    python jee_data.py
"""

import ast
import base64
import csv
import json
import os
from pathlib import Path

# jee_advanced_combined_fixed.csv has at least one field past Python's
# stdlib default (131072 bytes) -- csv.DictReader raised _csv.Error before
# this. sys.maxsize overflows the underlying C long on some platforms, so
# use a large-but-safe fixed value instead.
csv.field_size_limit(10_000_000)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
# mmJEE-Eval (JEE Advanced) lives outside this repo; point MMJEE_DATASET_ROOT at
# its final_dataset/ folder (the one holding jee_advanced_combined_fixed.csv).
DATASET_ROOT = Path(os.environ.get("MMJEE_DATASET_ROOT", _REPO_ROOT / "data" / "mmjee_eval" / "final_dataset"))
HARD_CSV_DEFAULT = _REPO_ROOT / "datasets" / "jee_hard_questions_math.csv"
COMBINED_CSV_DEFAULT = DATASET_ROOT / "jee_advanced_combined_fixed.csv"
INSTRUCTIONS_JSON_PATH = _REPO_ROOT / "datasets" / "mmjee_eval" / "instructions.json"

_INSTRUCTIONS_CACHE = None


def load_instructions():
    global _INSTRUCTIONS_CACHE
    if _INSTRUCTIONS_CACHE is None:
        with open(INSTRUCTIONS_JSON_PATH, encoding="utf-8") as f:
            _INSTRUCTIONS_CACHE = json.load(f)
    return _INSTRUCTIONS_CACHE


def _parse_acceptable_values(raw):
    """Parse an acceptable_values string to list[float], or return None."""
    if not raw or not raw.strip():
        return None
    try:
        parsed = ast.literal_eval(raw.strip())
        if isinstance(parsed, list):
            return [float(v) for v in parsed]
    except (ValueError, SyntaxError):
        pass
    return None


def load_combined_bank(combined_csv_path=COMBINED_CSV_DEFAULT):
    """Return dict: image_filename → problem dict.

    Warns on duplicate image_filename and takes the first occurrence.
    """
    instructions = load_instructions()
    bank = {}
    duplicates = []

    with open(combined_csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img = row.get("image_filename", "").strip()
            if not img:
                continue
            if img in bank:
                duplicates.append(img)
                continue

            qt = row.get("question_type", "").strip()
            lang = row.get("language", "").strip()

            section_instructions = ""
            if lang in instructions and qt in instructions[lang]:
                section_instructions = instructions[lang][qt]

            av = _parse_acceptable_values(row.get("acceptable_values", ""))

            year = row.get("year", "").strip()
            paper = row.get("paper", "").strip()
            qid = row.get("question_id", "").strip()

            rel_path = row.get("image_path", "").strip()
            image_path_abs = str(DATASET_ROOT / rel_path) if rel_path else ""

            entry = {
                "question_id": qid,
                "image_filename": img,
                "image_path_abs": image_path_abs,
                "subject": row.get("subject", "").strip(),
                "question_type": qt,
                "year": year,
                "paper": paper,
                "language": lang,
                "answer": row.get("answer", "").strip(),
                "acceptable_values": av,
                "section_instructions": section_instructions,
            }
            entry["_qid_slug"] = make_qid_slug(entry)
            bank[img] = entry

    if duplicates:
        print(f"WARNING: {len(duplicates)} duplicate image_filename(s) in combined CSV "
              f"(first occurrence kept): {duplicates[:5]}")

    return bank


def make_qid_slug(problem):
    """Return a unique, filesystem-safe identifier for a problem.

    Uses the image_filename stem (without extension) since it is guaranteed
    unique — it is the bank's primary key. It already encodes
    year/paper/language/question_id/page, so it remains human-readable.
    Falls back to the composite field slug for problems without a filename.
    """
    img = problem.get("image_filename", "")
    if img:
        stem = img.rsplit(".", 1)[0]  # strip .png / .jpg
        return stem
    year = problem.get("year", "")
    paper = problem.get("paper", "")
    lang = problem.get("language", "")
    qid = problem.get("question_id", "")
    return f"{year}_{paper}_{lang}_{qid}"


def load_hard_problems(hard_csv_path=HARD_CSV_DEFAULT,
                       combined_csv_path=COMBINED_CSV_DEFAULT,
                       subject_filter="Mathematics"):
    """Load JEE Advanced hard problems.

    For each row in the hard CSV, look up image_filename in the combined bank.
    The combined CSV is authoritative for question_type, answer, acceptable_values.
    Filters to subject == subject_filter.
    """
    bank = load_combined_bank(combined_csv_path)
    problems = []
    missing = []

    with open(hard_csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img = row.get("image_filename", "").strip()
            if not img:
                continue
            if img not in bank:
                missing.append(img)
                continue
            prob = bank[img]
            if subject_filter and prob.get("subject") != subject_filter:
                continue
            problems.append(prob)

    if missing:
        print(f"WARNING: {len(missing)} hard CSV row(s) not found in combined bank: {missing[:5]}")

    return problems


def load_full_problems(combined_csv_path=COMBINED_CSV_DEFAULT,
                       subject_filter="Mathematics"):
    """Load all JEE Advanced problems for a subject.

    Includes all question types (MCQ-Single, MCQ-Multiple, Numerical, Matching).
    Sorted by (year, paper, language, question_type, question_id) for determinism.
    """
    bank = load_combined_bank(combined_csv_path)
    problems = [p for p in bank.values() if p.get("subject") == subject_filter]

    def sort_key(p):
        return (
            p.get("year", ""),
            p.get("paper", ""),
            p.get("language", ""),
            p.get("question_type", ""),
            p.get("question_id", ""),
        )

    problems.sort(key=sort_key)
    return problems


def encode_image_base64(image_path):
    """Return (base64_string, media_type) or (None, None) if file missing."""
    path = Path(image_path)
    if not path.exists():
        return None, None
    media_type = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }.get(path.suffix.lower(), "image/png")
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8"), media_type


def _step_size(values):
    """Detect step size from a sorted list. Returns 1e-6 for single-value lists."""
    if len(values) <= 1:
        return 1e-6
    sorted_vals = sorted(set(values))
    if len(sorted_vals) == 1:
        return 1e-6
    deltas = [sorted_vals[i + 1] - sorted_vals[i] for i in range(len(sorted_vals) - 1)]
    return min(deltas)


def _round_to_step(x, step):
    return round(x / step) * step


def check_answer(extracted, problem):
    """Return True if extracted model answer matches the problem's correct answer.

    - MCQ-Single / Matching: strip + upper, string equality vs problem['answer']
    - MCQ-Multiple: strip + upper, string equality vs problem['answer'] (sorted A-D)
    - Numerical: round model float to acceptable_values step precision, check membership
    """
    if extracted is None:
        return False

    qt = problem.get("question_type", "")
    answer = problem.get("answer", "")
    acceptable_values = problem.get("acceptable_values")

    if qt in ("MCQ-Single", "Matching"):
        return extracted.strip().upper() == answer.strip().upper()

    if qt == "MCQ-Multiple":
        return extracted.strip().upper() == answer.strip().upper()

    if qt == "Numerical":
        if not acceptable_values:
            return False
        try:
            val = float(extracted.strip())
        except (ValueError, TypeError):
            return False
        # JEE instructs 2 dp rounding; round both sides to 2 dp then compare exactly.
        # This handles float noise (e.g. 10.004 → 10.0) across all step sizes.
        rounded_val = round(val, 2)
        return any(abs(rounded_val - round(v, 2)) < 1e-9 for v in acceptable_values)

    return False


if __name__ == "__main__":
    print("=== jee_data self-test ===\n")

    # test loading
    hard = load_hard_problems()
    print(f"Hard problems loaded:  {len(hard)}")
    full = load_full_problems()
    print(f"Full problems loaded:  {len(full)}")

    # check all Numerical rows have acceptable_values
    num_rows = [p for p in full if p["question_type"] == "Numerical"]
    missing_av = [p["_qid_slug"] for p in num_rows if not p["acceptable_values"]]
    if missing_av:
        print(f"WARNING: Numerical rows missing acceptable_values: {missing_av[:5]}")
    else:
        print(f"Numerical rows: {len(num_rows)} all have acceptable_values OK")

    # check slug uniqueness
    slugs = [p["_qid_slug"] for p in full]
    if len(slugs) != len(set(slugs)):
        from collections import Counter
        dup = [s for s, c in Counter(slugs).items() if c > 1]
        print(f"WARNING: Non-unique slugs: {dup[:5]}")
    else:
        print(f"All {len(slugs)} slugs are unique OK")

    # check question type distribution
    from collections import Counter
    qt_counts = Counter(p["question_type"] for p in full)
    print(f"Question types: {dict(qt_counts)}")

    print("\n--- Numerical scoring tests ---")

    def _make_prob(qt, answer, av=None):
        return {"question_type": qt, "answer": answer, "acceptable_values": av}

    # single-value list
    assert check_answer("10", _make_prob("Numerical", "10", [10.0])), "10 in [10.0]"
    assert check_answer("10.0", _make_prob("Numerical", "10", [10.0])), "10.0 in [10.0]"
    assert check_answer("10.00", _make_prob("Numerical", "10", [10.0])), "10.00 in [10.0]"
    assert check_answer("10.004", _make_prob("Numerical", "10", [10.0])), "10.004→10 in [10.0]"
    assert not check_answer("11", _make_prob("Numerical", "10", [10.0])), "11 not in [10.0]"

    # range list (step 0.01)
    av_range = [round(8.7 + 0.01 * i, 2) for i in range(41)]  # 8.70..9.10
    assert check_answer("8.875", _make_prob("Numerical", "", av_range)), "8.875→8.88 in range"
    assert check_answer("8.7", _make_prob("Numerical", "", av_range)), "8.7 in range"
    assert check_answer("9.1", _make_prob("Numerical", "", av_range)), "9.1 in range"
    assert not check_answer("9.11", _make_prob("Numerical", "", av_range)), "9.11 not in range"

    print("  All Numerical scoring tests passed OK")

    print("\n--- MCQ scoring tests ---")
    assert check_answer("AC", _make_prob("MCQ-Multiple", "AC")), "AC == AC"
    assert not check_answer("CA", _make_prob("MCQ-Multiple", "AC")), "CA != AC (strict sorted)"
    assert check_answer("A", _make_prob("MCQ-Single", "A")), "A == A"
    assert check_answer("a", _make_prob("MCQ-Single", "A")), "a == A (case-insensitive)"
    assert check_answer("B", _make_prob("Matching", "B")), "Matching B == B"
    print("  All MCQ scoring tests passed OK")

    print("\n=== All self-tests passed ===")
