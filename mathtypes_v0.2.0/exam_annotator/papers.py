"""Registry of every source PDF across all six exams the annotator drives.

Each entry maps a short `paper_key` (used in filenames/ids and the output
subfolder under `annotations/<exam>/`) to its question PDF, optional solution
PDF, optional answer-key PDF (reference only — never opened by the app), and
a handful of annotation-panel defaults.

`paper_key` must be filesystem-safe (lowercase, underscores only).

Filenames across these five newly-collected exams are wildly inconsistent
(see the year/phase parsing notes inline below), so TMUA/CMI/ITA are built
from a small generator over a regular pattern, while STEP and IME — where
every year breaks the pattern in a different way — are hand-written literal
dicts. Run `verify_registry.py` before annotating anything from this file;
it confirms every path resolves and prints page-1 text so ambiguous
Brazilian filenames (no year, a stray space, a near-duplicate pair) can be
eyeballed against the actual PDF content.
"""

from pathlib import Path
from typing import NamedTuple, Optional

_DATASETS_DIR = Path(__file__).resolve().parent.parent.parent / "datasets"
_CSIR_DIR = _DATASETS_DIR / "csir_net_math_papers"


class PaperInfo(NamedTuple):
    key: str                          # "tmua_2019_p1" -- filesystem-safe, names the output dir
    exam: str                         # "oxford_tmua"
    title: str
    year: int
    paper_label: str                  # "Paper 1" | "STEP 2" | "1ª fase (objetiva)" | ...
    question_pdf: Path
    solution_pdf: Optional[Path]      # None -> Tab has no second document; use clipboard capture
    answer_key_pdf: Optional[Path]    # reference only; the app never opens this
    solution_source_url: str          # non-empty only when solution_pdf is None (Brazil / Poliedro)
    languages: tuple                  # e.g. ("English",) or ("English", "Hindi")
    subject_filter: bool              # True on multi-subject papers -> annotate math questions only
    default_marks: str
    default_negative_marks: str
    # --- split + page-range fields (added for the training registry) ---
    split: str = "eval"               # "eval" | "train" -- selects the output ROOT (see storage.py)
    # Some papers carry questions and solutions in ONE PDF at different page
    # spans (the CSIR-NET coaching transcriptions). These are 1-indexed
    # INCLUSIVE (first, last) spans; None means "the whole PDF". When
    # question_pdf and solution_pdf are the same file the app shares a single
    # renderer between the two panes and confines each pane to its own span.
    question_page_range: Optional[tuple] = None
    solution_page_range: Optional[tuple] = None
    # True when one PDF presents each question immediately followed by its own
    # worked solution (the Resonance JEE booklets), rather than a block of
    # questions and then a block of solutions (the CSIR-NET transcriptions).
    # Both panes then legitimately share the SAME span, which is otherwise
    # treated as a transposed-range error by verify_registry.py.
    interleaved_solutions: bool = False


def _pi(key, exam, title, year, paper_label, question_pdf, solution_pdf=None,
        answer_key_pdf=None, solution_source_url="", languages=("English",),
        subject_filter=False, default_marks="", default_negative_marks="0",
        split="eval", question_page_range=None, solution_page_range=None,
        interleaved_solutions=False) -> PaperInfo:
    return PaperInfo(
        key=key, exam=exam, title=title, year=year, paper_label=paper_label,
        question_pdf=question_pdf, solution_pdf=solution_pdf, answer_key_pdf=answer_key_pdf,
        solution_source_url=solution_source_url, languages=languages,
        subject_filter=subject_filter, default_marks=default_marks,
        default_negative_marks=default_negative_marks,
        split=split, question_page_range=question_page_range,
        solution_page_range=solution_page_range,
        interleaved_solutions=interleaved_solutions,
    )


PAPERS: "dict[str, PaperInfo]" = {}


# ---------------------------------------------------------------------------
# Oxford TMUA -- fully regular: TMUA-{year}-paper-{n}[-worked-answers].pdf,
# one TMUA-{year}-answer-keys.pdf per year covering both papers.
# ---------------------------------------------------------------------------
_TMUA_DIR = _DATASETS_DIR / "oxford_tmua"
for _year in (2019, 2020, 2021, 2022, 2023):
    _answer_key = _TMUA_DIR / f"TMUA-{_year}-answer-keys.pdf"
    for _n in (1, 2):
        _key = f"tmua_{_year}_p{_n}"
        PAPERS[_key] = _pi(
            key=_key, exam="oxford_tmua",
            title=f"Oxford TMUA {_year} -- Paper {_n}",
            year=_year, paper_label=f"Paper {_n}",
            question_pdf=_TMUA_DIR / f"TMUA-{_year}-paper-{_n}.pdf",
            solution_pdf=_TMUA_DIR / f"TMUA-{_year}-paper-{_n}-worked-answers.pdf",
            answer_key_pdf=_answer_key,
            languages=("English",),
            default_marks="1", default_negative_marks="0",
        )


# ---------------------------------------------------------------------------
# CMI Entrance MSc/PhD -- role comes from the folder, not the filename.
# The solutions PDF also carries the answer key.
# ---------------------------------------------------------------------------
_CMI_DIR = _DATASETS_DIR / "cmi_entrance_msc_phd"
for _year in (2022, 2023, 2024, 2025, 2026):
    _key = f"cmi_{_year}"
    _solutions = _CMI_DIR / "solutions" / f"pgmath{_year}-solutions.pdf"
    PAPERS[_key] = _pi(
        key=_key, exam="cmi_entrance_msc_phd",
        title=f"CMI Entrance MSc/PhD {_year} -- Mathematics",
        year=_year, paper_label="Mathematics",
        question_pdf=_CMI_DIR / "ques_paper" / f"pgmath{_year}.pdf",
        solution_pdf=_solutions,
        answer_key_pdf=_solutions,
        languages=("English",),
        default_marks="", default_negative_marks="0",
    )


# ---------------------------------------------------------------------------
# Cambridge STEP II/III -- every year breaks the naming pattern differently:
#   2020: "v2" question paper; Mark Scheme and Worked Solutions are SEPARATE
#         files (the only year that splits them) -> use Worked Solutions.
#   2021: "Question Paper" + "Examiner's Report and Mark Scheme" (apostrophe-s).
#   2022: "Question Paper" + "Examiners' Report and Mark Scheme" (plural
#         possessive) with a stray double space before "Examiners'".
#   2023: "0623_STEP_n_QP.pdf" (0623 = June 2023, NOT a year) + combined
#         report, with a "_170424" build-date suffix on the STEP 3 report.
#   2024: same shape as 2022/23 but no double-space/suffix quirks.
#   2025: lower-case "Question paper" / "Examiners' report and Mark scheme".
# Folder name casing also flips ("Past papers" vs "Past Papers", 2021 only).
# Hand-written literal dict on purpose -- a regex here would be more fragile
# than just listing 12 entries once.
# ---------------------------------------------------------------------------
_STEP_DIR = _DATASETS_DIR / "cambridge_step_ii_iii"
_STEP_FILES = {
    (2020, 2): ("2020 Past papers/STEP 2 2020 v2.pdf",
                "2020 Past papers/STEP 2 2020 Examiner's Report and Worked Solutions.pdf"),
    (2020, 3): ("2020 Past papers/STEP 3 2020 v2.pdf",
                "2020 Past papers/STEP 3 2020 Examiner's Report and Worked Solutions.pdf"),
    (2021, 2): ("2021 Past Papers/STEP 2 2021 Question Paper.pdf",
                "2021 Past Papers/STEP 2 2021 Examiner's Report and Mark Scheme.pdf"),
    (2021, 3): ("2021 Past Papers/STEP 3 2021 Question Paper.pdf",
                "2021 Past Papers/STEP 3 2021 Examiner's Report and Mark Scheme.pdf"),
    (2022, 2): ("2022 Past papers/STEP 2 2022 Question Paper.pdf",
                "2022 Past papers/STEP 2 2022  Examiners' Report and Mark Scheme.pdf"),
    (2022, 3): ("2022 Past papers/STEP 3 2022 Question Paper.pdf",
                "2022 Past papers/STEP 3 2022 Examiners' Report and Mark Scheme.pdf"),
    (2023, 2): ("2023 Past papers/0623_STEP_2_QP.pdf",
                "2023 Past papers/STEP 2 2023 Examiners' Report and Mark Scheme.pdf"),
    (2023, 3): ("2023 Past papers/0623_STEP_3_QP.pdf",
                "2023 Past papers/STEP 3 2023 Examiners' Report and Mark Scheme_170424.pdf"),
    (2024, 2): ("2024 Past papers/STEP 2 2024 Question Paper.pdf",
                "2024 Past papers/STEP 2 2024 Examiners' Report and Mark Scheme.pdf"),
    (2024, 3): ("2024 Past papers/STEP 3 2024 Question Paper.pdf",
                "2024 Past papers/STEP 3 2024 Examiners' Report and Mark Scheme.pdf"),
    (2025, 2): ("2025 Past papers/STEP 2 2025 Question paper.pdf",
                "2025 Past papers/STEP 2 2025 Examiners' report and Mark scheme.pdf"),
    (2025, 3): ("2025 Past papers/STEP 3 2025 Question paper.pdf",
                "2025 Past papers/STEP 3 2025 Examiners' report and Mark scheme.pdf"),
}
for (_year, _paper_no), (_qp, _sol) in _STEP_FILES.items():
    _key = f"step_{_year}_{_paper_no}"
    PAPERS[_key] = _pi(
        key=_key, exam="cambridge_step_ii_iii",
        title=f"Cambridge STEP {_paper_no} {_year}",
        year=_year, paper_label=f"STEP {_paper_no}",
        question_pdf=_STEP_DIR / _qp,
        solution_pdf=_STEP_DIR / _sol,
        # the report/mark-scheme file also serves as the reference key
        answer_key_pdf=_STEP_DIR / _sol,
        languages=("English",),
        default_marks="20", default_negative_marks="0",
    )


# ---------------------------------------------------------------------------
# Brazilian ITA -- regular except the gabarito token order flips in 2025/26
# ("gabarito_{year}_fase1" -> "gabarito_fase1_{year}"). No solution PDF for
# either phase; 2ª fase solutions come from Poliedro via clipboard capture.
# ---------------------------------------------------------------------------
_ITA_DIR = _DATASETS_DIR / "brazil_ita"
_ITA_POLIEDRO_URL = "https://poliedroresolve.sistemapoliedro.com.br/vestibulares/ita"
_ITA_GABARITO = {
    2022: "gabarito_2022_fase1.pdf",
    2023: "gabarito_2023_fase1.pdf",
    2024: "gabarito_2024_fase1.pdf",
    2025: "gabarito_fase1_2025.pdf",
    2026: "gabarito_fase1_2026.pdf",
}
for _year in (2022, 2023, 2024, 2025, 2026):
    _key_f1 = f"ita_{_year}_fase1"
    PAPERS[_key_f1] = _pi(
        key=_key_f1, exam="brazil_ita",
        title=f"ITA {_year} -- 1ª fase (objetiva)",
        year=_year, paper_label="1ª fase (objetiva)",
        question_pdf=_ITA_DIR / f"{_year}_fase1_question_paper.pdf",
        solution_pdf=None,
        answer_key_pdf=_ITA_DIR / _ITA_GABARITO[_year],
        solution_source_url=_ITA_POLIEDRO_URL,
        languages=("Portuguese",), subject_filter=True,
        default_marks="1", default_negative_marks="0",
    )
    _key_2f = f"ita_{_year}_2f"
    PAPERS[_key_2f] = _pi(
        key=_key_2f, exam="brazil_ita",
        title=f"ITA {_year} -- 2ª fase (discursiva), Matemática",
        year=_year, paper_label="2ª fase (discursiva)",
        question_pdf=_ITA_DIR / f"matematica_{_year}_2f_question_paper.pdf",
        solution_pdf=None,
        answer_key_pdf=None,
        solution_source_url=_ITA_POLIEDRO_URL,
        languages=("Portuguese",), subject_filter=False,
        default_marks="10", default_negative_marks="0",
    )


# ---------------------------------------------------------------------------
# Brazilian IME -- the messiest of all five, and Phase 0 (verify_registry.py)
# caught a real mismatch here that this file originally got wrong: the
# provisional "one cycle called 2024/25" guess below was WRONG. Every IME
# question/key PDF prints its own vestibular cycle on page 1, and reading
# those (not the filenames) shows there are actually SEVEN cycles, not six,
# with two of them each missing one half:
#
#   - `Gabarito_Prova_Objetiva_1_FASE.pdf` (no year in its filename) prints
#     "VESTIBULAR 2023-2024" on page 1 -- it is the 2023/24 objetiva ANSWER
#     KEY, not a 2024/25 key as its year-less filename first suggested.
#   - `CFG_Matematica_Discursiva_24.pdf` (filename suffix "_24" is
#     ambiguous) prints "CADERNO DE QUESTÕES 2023/2024" on page 1 -- it is
#     the 2023/24 DISCURSIVA question paper, not 2024/25.
#   - `CFG_Objetiva_24_25_question_paper.pdf` genuinely prints "2024/2025"
#     on its own page 1, so it really is the 2024/25 objetiva QUESTION
#     PAPER -- but no matching 2024/25 objetiva answer key was ever
#     collected, and no 2024/25 discursiva question paper exists in this
#     download at all.
#
# Net effect on what's annotatable (still 12 IME paper units total, just
# correctly attributed): the 2023/24 cycle has a discursiva question paper
# but NO objetiva question paper (only an orphaned key -- nothing to bbox
# on, so no PaperInfo is registered for it; the key sits in
# _IME_ORPHAN_ANSWER_KEYS below as a to-do rather than silently vanishing).
# The 2024/25 cycle has an objetiva question paper but no key and no
# discursiva paper.
#
# `CFG1fase2021_question _paper.pdf` has a stray space before "_paper". The
# 2019/20 and 2020/21 discursiva papers were a byte-identical duplicate pair
# until the user replaced the 2019/20 file; verify_registry.py confirms they
# now differ. Hand-written literal dict -- a regex would be more fragile
# than just listing these once.
# ---------------------------------------------------------------------------
_IME_DIR = _DATASETS_DIR / "brazil_ime"
_IME_POLIEDRO_URL = "https://poliedroresolve.sistemapoliedro.com.br/vestibulares/ime"

# cycle -> (year, objetiva_qp | None, objetiva_key | None, discursiva_qp | None)
_IME_CYCLES = {
    "2019_20": ("2019/20", "CFG_PROVA_OBJETIVA_2019_20.pdf",
                "CFG_GABARITO_DEFINITIVO_PROVA_OBJETIVA_2019_20.pdf",
                "CFG_Prova_discursiva_de_Matematica_2019_20.pdf"),
    "2020_21": ("2020/21", "Prova_Objetiva_1_FASE_2020_21.pdf",
                "Gabarito_Prova_Objetiva_1_FASE_2020_21.pdf",
                "Prova_discursiva_de_Matematica_2020_21.pdf"),
    "2021_22": ("2021/22", "CFG1fase2021_question _paper.pdf",  # stray space before "_paper" -- verbatim
                "GabaritoDEFINITIVO_CFG1fase2021.pdf",
                "CFG2021_matematica_discursive.pdf"),
    "2022_23": ("2022/23", "provaobjetiva2022_question_paper.pdf",
                "gabaritooficialbjetiva2022_2023.pdf",  # sic: "bjetiva" typo, verbatim
                "provadiscursivadematematica2022_2023.pdf"),
    "2023_24": ("2023/24", None,                                    # objetiva QP was never collected
                "Gabarito_Prova_Objetiva_1_FASE.pdf",                # orphan key -- confirmed by its own page-1 text
                "CFG_Matematica_Discursiva_24.pdf"),                 # confirmed 2023/24 by its own page-1 text
    "2024_25": ("2024/25", "CFG_Objetiva_24_25_question_paper.pdf",  # confirmed 2024/25 by its own page-1 text
                None,                                                # no matching key was collected
                None),                                                # no discursiva paper exists for this cycle
    "2025_26": ("2025/26", "Prova1fase2025OBJETIVA_question_paper.pdf",
                "Gabarito_FINAL_2025-2026OBJETIVA.pdf",
                "Prova_Discursiva_MATEMATICA_CFG25_26.pdf"),
}

# Answer keys with no question paper to pair them with -- not registered as
# a PaperInfo (nothing to bbox on), kept here so the gap stays visible
# instead of silently disappearing. Collect the missing 2023/24 objetiva
# question paper to make this pair annotatable.
IME_ORPHAN_ANSWER_KEYS = {
    "2023_24_objetiva": _IME_DIR / "Gabarito_Prova_Objetiva_1_FASE.pdf",
}

for _cycle, (_label, _obj_qp, _obj_key, _disc_qp) in _IME_CYCLES.items():
    _year = int(_cycle.split("_")[0])
    if _obj_qp is not None:
        _key_obj = f"ime_{_cycle}_objetiva"
        PAPERS[_key_obj] = _pi(
            key=_key_obj, exam="brazil_ime",
            title=f"IME {_label} -- 1ª fase (objetiva)",
            year=_year, paper_label="1ª fase (objetiva)",
            question_pdf=_IME_DIR / _obj_qp,
            solution_pdf=None,
            answer_key_pdf=(_IME_DIR / _obj_key) if _obj_key else None,
            solution_source_url=_IME_POLIEDRO_URL,
            languages=("Portuguese",), subject_filter=True,
            default_marks="1", default_negative_marks="0",
        )
    if _disc_qp is not None:
        _key_disc = f"ime_{_cycle}_discursiva"
        PAPERS[_key_disc] = _pi(
            key=_key_disc, exam="brazil_ime",
            title=f"IME {_label} -- 2ª fase (discursiva), Matemática",
            year=_year, paper_label="2ª fase (discursiva)",
            question_pdf=_IME_DIR / _disc_qp,
            solution_pdf=None,
            answer_key_pdf=None,
            solution_source_url=_IME_POLIEDRO_URL,
            languages=("Portuguese",), subject_filter=False,
            default_marks="10", default_negative_marks="0",
        )


# ---------------------------------------------------------------------------
# CSIR-NET Mathematical Sciences -- folded in from csir_net_annotator/.
# Bilingual (English + Hindi); no solution PDF (worked solutions were never
# collected for any of these five papers).
#
# 2021/2022/2023 filenames are inconsistent about singular/plural
# ("SCIENCE" vs "SCIENCES") -- verbatim, confirmed against the actual files
# in datasets/csir_net_math_papers/.
# ---------------------------------------------------------------------------
for _key, _year, _fname in (
    ("csir_net_2021", 2021, "MATHEMATICAL SCIENCE 2021.pdf"),
    ("csir_net_2022", 2022, "MATHEMATICAL SCIENCES 2022.pdf"),
    ("csir_net_2023", 2023, "MATHEMATICAL SCIENCE 2023.pdf"),
    ("csir_net_2024", 2024, "MATHEMATICAL SCIENCES 25JUL24.pdf"),
    ("csir_net_2025", 2025, "MATHEMATICAL SCIENCES 28JUL25.pdf"),
):
    PAPERS[_key] = _pi(
        key=_key, exam="csir_net",
        title=f"CSIR-NET Mathematical Sciences {_year}",
        year=_year, paper_label="Mathematical Sciences",
        question_pdf=_CSIR_DIR / _fname,
        solution_pdf=None, answer_key_pdf=None,
        languages=("English", "Hindi"),
        default_marks="2", default_negative_marks="0.5",
    )



# ===========================================================================
# TRAINING SPLIT -- the disjoint, older PYQ corpus the MathTypes type
# registry is built FROM (the eval entries above are what it is measured ON).
#
# Everything below sets split="train", which sends output to a separate root
# (`annotations_training/`, see storage.py) so a training record can never be
# written into the eval corpus by a mis-typed --paper.
#
# Disjointness from the eval split, verified by year rather than assumed:
#     TMUA      train 2016-2018 + specimen | eval 2019-2023
#     CMI       train 2015-2019            | eval 2022-2026
#     ITA       train 2015-2019            | eval 2022-2026
#     IME       train 2012/13-2017/18      | eval 2019/20-2025/26
#     CSIR-NET  train 26Nov20, 16Feb22, 07Jun23 | eval: only 2024 and 2025 are
#               actually annotated. NOTE the eval registry still DECLARES
#               csir_net_2021/2022/2023, whose PDFs are no longer on disk;
#               csir_net_2022 (16 Feb 2022) and csir_net_2023 (June 2023)
#               would collide head-on with the training papers below if they
#               were ever re-collected and annotated. Resolve that before
#               adding either to the eval set.
#     JEE Adv   train 2012-2016            | eval 2019-2025 (datasets/mmjee_eval)
#
# Keys are prefixed `train_` so a record id is self-describing in any merged
# manifest and can never collide with an eval key in the single PAPERS dict.
# ===========================================================================

_TRAIN_DIR = _DATASETS_DIR / "training_data"


# --- Oxford TMUA (train) ---------------------------------------------------
# Fully regular, same shape as the eval TMUA block. 2016 is UCLES's "Practice
# paper" and the specimen pair prints "(c) UCLES 2017" on page 1 -- the year
# recorded here is the one the PDF itself states, not one inferred from the
# filename.
_TRAIN_TMUA_DIR = _TRAIN_DIR / "oxford_tmua"
for _year in (2016, 2017, 2018):
    _answer_key = _TRAIN_TMUA_DIR / f"TMUA-{_year}-answer-keys.pdf"
    for _n in (1, 2):
        _key = f"train_tmua_{_year}_p{_n}"
        PAPERS[_key] = _pi(
            key=_key, exam="oxford_tmua", split="train",
            title=f"Oxford TMUA {_year} -- Paper {_n} (train)",
            year=_year, paper_label=f"Paper {_n}",
            question_pdf=_TRAIN_TMUA_DIR / f"TMUA-{_year}-paper-{_n}.pdf",
            solution_pdf=_TRAIN_TMUA_DIR / f"TMUA-{_year}-paper-{_n}-worked-answers.pdf",
            answer_key_pdf=_answer_key,
            languages=("English",),
            default_marks="1", default_negative_marks="0",
        )
for _n in (1, 2):
    _key = f"train_tmua_specimen_p{_n}"
    PAPERS[_key] = _pi(
        key=_key, exam="oxford_tmua", split="train",
        title=f"Oxford TMUA early specimen -- Paper {_n} (train)",
        year=2017, paper_label=f"Specimen Paper {_n}",
        question_pdf=_TRAIN_TMUA_DIR / f"TMUA-early-specimen-paper-{_n}.pdf",
        solution_pdf=_TRAIN_TMUA_DIR / f"TMUA-early-specimen-paper-{_n}-worked-answers.pdf",
        answer_key_pdf=_TRAIN_TMUA_DIR / "TMUA-early-specimen-paper-answer-keys.pdf",
        languages=("English",),
        default_marks="1", default_negative_marks="0",
    )


# --- CMI Entrance MSc/PhD (train) -----------------------------------------
# Flat layout, unlike the eval CMI block's ques_paper/ + solutions/ subdirs.
# The solutions PDF doubles as the answer key, same as eval.
_TRAIN_CMI_DIR = _TRAIN_DIR / "cmi_entrance_msc_phd"
for _year in (2015, 2016, 2017, 2018, 2019):
    _key = f"train_cmi_{_year}"
    _solutions = _TRAIN_CMI_DIR / f"pgmath{_year}-solutions.pdf"
    PAPERS[_key] = _pi(
        key=_key, exam="cmi_entrance_msc_phd", split="train",
        title=f"CMI Entrance MSc/PhD {_year} -- Mathematics (train)",
        year=_year, paper_label="Mathematics",
        question_pdf=_TRAIN_CMI_DIR / f"pgmath{_year}.pdf",
        solution_pdf=_solutions, answer_key_pdf=_solutions,
        languages=("English",),
        default_marks="", default_negative_marks="0",
    )


# --- Brazilian ITA (train) -------------------------------------------------
# 2015-2018 are NOT split by phase the way the eval years are: each
# `matematica_{year}.pdf` is the single combined Matematica booklet, verified
# by its own text -- questions 1-20 are multiple choice and the booklet then
# states "AS QUESTOES DISSERTATIVAS, NUMERADAS DE 21 A 30..." before the ten
# open questions. One paper unit per year, covering both; set is_proof per
# question in the panel (Q21-30 are the dissertativas).
#
# 2019 is the only training year shaped like the eval years: a full 1a fase
# booklet across all five subjects (subject_filter -> annotate Matematica
# only) plus a separate 10-question 2a fase math paper.
#
# No solution PDFs for any of these -- worked solutions come from Poliedro
# via clipboard capture (V), same as the eval ITA/IME papers.
_TRAIN_ITA_DIR = _TRAIN_DIR / "brazil_ita"
for _year in (2015, 2016, 2017, 2018):
    _key = f"train_ita_{_year}_matematica"
    PAPERS[_key] = _pi(
        key=_key, exam="brazil_ita", split="train",
        title=f"ITA {_year} -- Matematica (Q1-20 objetiva + Q21-30 dissertativa) (train)",
        year=_year, paper_label="Matematica (combined)",
        question_pdf=_TRAIN_ITA_DIR / f"matematica_{_year}.pdf",
        solution_pdf=None,
        answer_key_pdf=_TRAIN_ITA_DIR / f"gabarito_{_year}.pdf",
        solution_source_url=_ITA_POLIEDRO_URL,
        languages=("Portuguese",), subject_filter=False,
        default_marks="1", default_negative_marks="0",
    )
PAPERS["train_ita_2019_fase1"] = _pi(
    key="train_ita_2019_fase1", exam="brazil_ita", split="train",
    title="ITA 2019 -- 1a fase (objetiva) (train)",
    year=2019, paper_label="1a fase (objetiva)",
    question_pdf=_TRAIN_ITA_DIR / "2019_fase1.pdf",
    solution_pdf=None,
    answer_key_pdf=_TRAIN_ITA_DIR / "gabarito_2019.pdf",
    solution_source_url=_ITA_POLIEDRO_URL,
    languages=("Portuguese",), subject_filter=True,
    default_marks="1", default_negative_marks="0",
)
PAPERS["train_ita_2019_2f"] = _pi(
    key="train_ita_2019_2f", exam="brazil_ita", split="train",
    title="ITA 2019 -- 2a fase (discursiva), Matematica (train)",
    year=2019, paper_label="2a fase (discursiva)",
    question_pdf=_TRAIN_ITA_DIR / "matematica_2019_2f.pdf",
    solution_pdf=None, answer_key_pdf=None,
    solution_source_url=_ITA_POLIEDRO_URL,
    languages=("Portuguese",), subject_filter=False,
    default_marks="10", default_negative_marks="0",
)


# --- Brazilian IME (train) -------------------------------------------------
# Unlike the eval IME block (where two cycles are each missing a half), all
# six training cycles are COMPLETE: objetiva question paper + objetiva
# answer key + discursiva math paper. Filenames are as inconsistent as ever
# -- the discursiva file is variously Mat_CFG_*, CFG_Mat_*, CFG-Matematica-*,
# CFG_Matematica_* and, in 2014/15 only, `2014_Matematica_IME.pdf`, whose
# page 1 prints "CADERNO DE QUESTOES 2014/2015" and so belongs to the
# 2014/15 cycle despite the bare "2014" in its name. Every mapping below was
# confirmed against page-1 text, not inferred from the filename.
_TRAIN_IME_DIR = _TRAIN_DIR / "brazil_ime"

# cycle -> (label, objetiva_qp, objetiva_key, discursiva_qp)
_TRAIN_IME_CYCLES = {
    "2012_13": ("2012/13", "Provas_Objetivas_CFG_2012_2013.pdf",
                "Gabarito_CFG-Objetiva-Definitivo_2012_2013.pdf",
                "Mat_CFG_2012_2013.pdf"),
    "2013_14": ("2013/14", "CFG-Objetiva-2013-2014.pdf",
                "CFG-Objetiva-2013-2014-Gabarito.pdf",
                "CFG_Mat_2013_2014.pdf"),
    "2014_15": ("2014/15", "CFG-Objetiva-2014-2015.pdf",
                "gab_def_1f_2014_2015.pdf",
                "2014_Matematica_IME.pdf"),           # page 1: "CADERNO DE QUESTOES 2014/2015"
    "2015_16": ("2015/16", "CFG-Objetiva-2015-2016.pdf",
                "CFG-Objetiva-2015-2016-Gabarito.pdf",
                "CFG-Matematica-2015-2016.pdf"),      # scanned: page 1 has no extractable text
    "2016_17": ("2016/17", "CFG-Objetiva-2016-2017.pdf",
                "CFG-Objetiva-2016-2017-Gabarito.pdf",
                "CFG-Matematica-2016-2017.pdf"),
    "2017_18": ("2017/18", "IME_CFG_Prova_Objetiva_2017_2018.pdf",  # scanned: no page-1 text
                "CFG_Gabarito_Objetiva_2017_2018.pdf",
                "CFG_Matematica_2017_2018.pdf"),
}

for _cycle, (_label, _obj_qp, _obj_key, _disc_qp) in _TRAIN_IME_CYCLES.items():
    _year = int(_cycle.split("_")[0])
    _key_obj = f"train_ime_{_cycle}_objetiva"
    PAPERS[_key_obj] = _pi(
        key=_key_obj, exam="brazil_ime", split="train",
        title=f"IME {_label} -- 1a fase (objetiva) (train)",
        year=_year, paper_label="1a fase (objetiva)",
        question_pdf=_TRAIN_IME_DIR / _obj_qp,
        solution_pdf=None,
        answer_key_pdf=_TRAIN_IME_DIR / _obj_key,
        solution_source_url=_IME_POLIEDRO_URL,
        languages=("Portuguese",), subject_filter=True,
        default_marks="1", default_negative_marks="0",
    )
    _key_disc = f"train_ime_{_cycle}_discursiva"
    PAPERS[_key_disc] = _pi(
        key=_key_disc, exam="brazil_ime", split="train",
        title=f"IME {_label} -- 2a fase (discursiva), Matematica (train)",
        year=_year, paper_label="2a fase (discursiva)",
        question_pdf=_TRAIN_IME_DIR / _disc_qp,
        solution_pdf=None, answer_key_pdf=None,
        solution_source_url=_IME_POLIEDRO_URL,
        languages=("Portuguese",), subject_filter=False,
        default_marks="10", default_negative_marks="0",
    )


# --- CSIR-NET Mathematical Sciences (train) --------------------------------
# These are the only papers in either split where questions and worked
# solutions share ONE PDF, at different page spans -- hence
# question_page_range / solution_page_range. The app shares a single renderer
# between the two panes when both point at the same file, and Tab flips
# between the two spans.
#
# All three are Anand Institute of Mathematics transcriptions, not the
# official NTA papers, so they are English-only (the official CSIR papers are
# bilingual). Registering them as ("English",) avoids the eval tool's
# English->Hindi paired-record flow, which would otherwise demand a Hindi
# crop that does not exist in these files.
#
# 16 Feb 2022 is the odd one out: only the SOLUTIONS were transcribed, so its
# question paper is the official NTA PDF from datasets/csir_net_math_papers/
# (the only training entry reaching outside datasets/training_data/). That
# solutions file keys questions by NTA Question ID -- "Qus: (ID 34)" -- not by
# question number, which is what the record's `external_question_id` field is
# for; put the ID there while annotating.
_TRAIN_CSIR_DIR = _TRAIN_DIR / "csir_net"

PAPERS["train_csir_net_26nov2020"] = _pi(
    key="train_csir_net_26nov2020", exam="csir_net", split="train",
    title="CSIR-NET Mathematical Sciences -- 26 Nov 2020 (Anand transcription) (train)",
    year=2020, paper_label="Mathematical Sciences",
    question_pdf=_TRAIN_CSIR_DIR / "CSIR MATHS 26 NOVEMBER Q & A.pdf",
    solution_pdf=_TRAIN_CSIR_DIR / "CSIR MATHS 26 NOVEMBER Q & A.pdf",
    answer_key_pdf=None,
    question_page_range=(1, 19), solution_page_range=(20, 39),
    languages=("English",),
    default_marks="2", default_negative_marks="0.5",
)
PAPERS["train_csir_net_16feb2022"] = _pi(
    key="train_csir_net_16feb2022", exam="csir_net", split="train",
    title="CSIR-NET Mathematical Sciences -- 16 Feb 2022 (train)",
    year=2022, paper_label="Mathematical Sciences",
    # official NTA question paper; the transcription covers solutions only
    question_pdf=_CSIR_DIR / "MATHEMATICAL SCIENCE 16FEB22.pdf",
    solution_pdf=_TRAIN_CSIR_DIR / "CSIR MATHS 16 FEBRUARY 2022 SOLUTIONS.pdf",
    answer_key_pdf=None,
    languages=("English",),
    default_marks="2", default_negative_marks="0.5",
)
PAPERS["train_csir_net_07jun2023"] = _pi(
    key="train_csir_net_07jun2023", exam="csir_net", split="train",
    title="CSIR-NET Mathematical Sciences -- 7 Jun 2023 (Anand transcription) (train)",
    year=2023, paper_label="Mathematical Sciences",
    question_pdf=_TRAIN_CSIR_DIR / "CSIR 7 JUNE 2023 QUESTIONS & ANSWERS.pdf",
    solution_pdf=_TRAIN_CSIR_DIR / "CSIR 7 JUNE 2023 QUESTIONS & ANSWERS.pdf",
    answer_key_pdf=None,
    question_page_range=(1, 19), solution_page_range=(20, 43),
    languages=("English",),
    default_marks="2", default_negative_marks="0.5",
)


# --- JEE Advanced (train) --------------------------------------------------
# A seventh exam, present ONLY in the training split -- the eval side's JEE
# Advanced set lives in datasets/mmjee_eval/ (2019-2025) and is driven by a
# different runner, so there is no eval PaperInfo to collide with.
#
# Three-subject papers (Physics/Chemistry/Maths) -> subject_filter=True:
# annotate the Mathematics part only. Marks vary by year and section, so
# default_marks is left blank rather than asserting a wrong number.
#
# THE CODE PROBLEM (2012-2014). JEE Advanced printed each paper in several
# codes that permute question order. For 2012, 2013 and 2014 the question
# paper collected here and the solutions booklet collected for it are
# DIFFERENT codes, so question N in one is not question N in the other:
#
#     2014 P1   2014_1.pdf = Code 1   vs  Resonance booklet = Code 8
#     2014 P2   2014_2.pdf = Code 1   vs  Resonance booklet = Code 2
#     2013 P1   2013_1.pdf (scanned)  vs  Resonance booklet = Code 3
#     2013 P2   2013_2.pdf (scanned)  vs  Resonance booklet = Code 3
#     2012 P1/P2  scanned papers      vs  booklet carries an all-codes key
#
# Pairing them would silently attach the wrong solution to every question.
# All six are therefore registered from the SOLUTIONS BOOKLET ALONE: these
# booklets reprint each question in full and follow it immediately with its
# own "Ans." and "Sol.", so one file supplies both panes and the pairing is
# consistent by construction. `2012_*.pdf`, `2013_*.pdf` and `2014_*.pdf`
# are deliberately NOT referenced by any entry.
#
# Consequence to keep in mind while annotating: the `question_number` you
# record is the BOOKLET's numbering, not the numbering of any question paper
# in this folder.
#
# Every span below is PART III - MATHEMATICS and was confirmed against the
# PDF itself -- by text where there is a text layer, and by rendering the
# pages where there is not (the 2013 booklets are pure scans). Confining
# both panes to the span skips the Physics and Chemistry halves.
_TRAIN_JEE_DIR = _TRAIN_DIR / "jee_adv"

# (year, paper) -> (booklet filename, math page span, boundary evidence)
_JEE_SELF_CONTAINED = {
    (2012, 1): ("IITJEE-Solutions-Answer-Key-2012-Solved-Test-Paper-1-E.pdf", (23, 36),
                "p23 'PART - III : MATHEMATICS'; p36 last solution; p37 all-codes ANSWER KEY"),
    (2012, 2): ("IITJEE-Solutions-Answer-Key-2012-Solved-Test-Paper-2-E.pdf", (23, 33),
                "p23 'PART - III : MATHEMATICS'; p33 Q60; p34 all-codes ANSWER KEY"),
    (2013, 1): ("Paper-1-Solutions-jee-advanced-solution-2013.pdf", (27, 45),
                "scan: p27 'PART - III MATHEMATICS' + Q41; p45 last solution; p46 Code-3 back cover"),
    (2013, 2): ("Paper-2-Solutions-jee-advanced-solution-2013.pdf", (38, 53),
                "scan: p38 'PART - III MATHEMATICS' banner MID-PAGE + Q41; p53 last solution; p54 Code-3 back cover"),
    (2014, 1): ("JEE-Advanced-2014-Solution-Paper-1-Code-8.pdf", (37, 57),
                "p37 'PART III - MATHEMATICS' + Q41; p57 Q60 Ans.+Sol.; p58 ORS bubbling cover"),
    (2014, 2): ("JEE-Advanced-2014-Solution-Paper-2.pdf", (45, 65),
                "p45 'PART- III - MATHEMATICS'; p65 last solution; p66 ORS bubbling cover"),
}

for (_year, _n), (_booklet, _span, _evidence) in sorted(_JEE_SELF_CONTAINED.items()):
    _key = f"train_jee_adv_{_year}_p{_n}"
    _pdf = _TRAIN_JEE_DIR / _booklet
    PAPERS[_key] = _pi(
        key=_key, exam="jee_advanced", split="train",
        title=f"JEE Advanced {_year} -- Paper {_n}, Mathematics (solutions booklet) (train)",
        year=_year, paper_label=f"Paper {_n}",
        question_pdf=_pdf,
        solution_pdf=_pdf,
        answer_key_pdf=_pdf,            # "Ans." lines are inline, per question
        question_page_range=_span, solution_page_range=_span,
        interleaved_solutions=True,
        languages=("English",), subject_filter=True,
        default_marks="", default_negative_marks="0",
    )

# 2015 and 2016 keep the ordinary pairing: a question paper plus a separate
# solutions PDF. Their question papers print NO code at all (2016's are the
# clean official typeset release, opening straight at "PART I : PHYSICS";
# 2015's covers read only "JEE (ADVANCED) 2015"), and the 2016 FIITJEE
# solutions declare no code either -- so there is no code mismatch of the
# kind above to correct. The 2015 booklets do declare Code 1 (P1) and Code 5
# (P2); if a question ever fails to line up with its solution there, these
# two entries should move into _JEE_SELF_CONTAINED as well.
_JEE_SOLUTIONS = {
    (2015, 1): "jee-advanced-2015-paper-1-solution-v3.pdf",
    (2015, 2): "jee-advanced-2015-paper-2-solution-v2.pdf",
    (2016, 1): "Document_Pdf_235_JEE_solutions_2016_paper1.pdf",
    (2016, 2): "Document_Pdf_236_JEE_solutions_2016_paper2.pdf",
}
for (_year, _n), _sol in sorted(_JEE_SOLUTIONS.items()):
    _key = f"train_jee_adv_{_year}_p{_n}"
    PAPERS[_key] = _pi(
        key=_key, exam="jee_advanced", split="train",
        title=f"JEE Advanced {_year} -- Paper {_n} (train)",
        year=_year, paper_label=f"Paper {_n}",
        question_pdf=_TRAIN_JEE_DIR / f"{_year}_{_n}.pdf",
        solution_pdf=_TRAIN_JEE_DIR / _sol,
        answer_key_pdf=_TRAIN_JEE_DIR / _sol,
        languages=("English",), subject_filter=True,
        default_marks="", default_negative_marks="0",
    )


SPLITS = ("eval", "train")


def papers_for_split(split: str) -> "list[PaperInfo]":
    return [p for p in PAPERS.values() if p.split == split]


def get_paper(key: str) -> PaperInfo:
    if key not in PAPERS:
        valid = ", ".join(sorted(PAPERS))
        raise KeyError(f"Unknown paper key {key!r}. Valid keys: {valid}")
    paper = PAPERS[key]
    if not paper.question_pdf.exists():
        raise FileNotFoundError(f"Question PDF for paper {key!r} not found at {paper.question_pdf}")
    if paper.solution_pdf is not None and not paper.solution_pdf.exists():
        raise FileNotFoundError(f"Solution PDF for paper {key!r} not found at {paper.solution_pdf}")
    return paper


def papers_for_exam(exam: str) -> "list[PaperInfo]":
    return [p for p in PAPERS.values() if p.exam == exam]


EXAMS = sorted({p.exam for p in PAPERS.values()})
