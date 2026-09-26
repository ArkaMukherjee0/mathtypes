# CSIR-NET Mathematical Sciences — Annotation Tool

Builds the CSIR-NET Mathematical Sciences eval set (no public dataset exists
for it, unlike JEE). A tkinter GUI to locate each question in an official
question paper PDF, draw a bounding box around it (English and Hindi blocks
are annotated as **separate records**, since the schema distinguishes them
via `language`), fill in the exam-software metadata fields printed above
each question, and save the crop as a PNG with a structured metadata record.
`correct_answer` is filled in from the official answer key (not present in
the paper itself) either during annotation or by editing `questions.jsonl`
afterwards.

This tool only does question extraction + metadata — MathTypes step-level
annotation (registry/verifier in `../../mathtypes/`) is a later stage and is
intentionally not wired in here.

## Setup

```
pip install -r requirements.txt
```

Needs PyMuPDF (`fitz`) to rasterize PDF pages.

## Running

```
python app.py --paper csir_net_2024 --page 5
python app.py                                    # prompts for a paper, resumes last page
```

`--paper` is one of the keys in `papers.py` (`csir_net_2024`, `csir_net_2025`).
Omit `--page` to resume where you left off for that paper (tracked in
`.state.json`); omit `--paper` to get a picker dialog.

## Workflow

1. Click-drag on the page to draw a box around one question block (metadata
   header + question text + options, in one language). If it spans a page
   break, navigate (arrow keys) and draw + add another box — crops
   accumulate until you finish the question.
2. Press **A** (or "Add crop") to commit the box — it turns green and
   appears in the thumbnail strip.
3. Fill in **Question Number** and **Question Id** (both printed in the
   paper's metadata header) and, once you have the answer key, **Correct
   Answer**.
4. Check **Language** — it defaults to English, and the "Format settings"
   fields default to the values that are constant for nearly every question
   in these papers (matching the exam-software boilerplate shown in the
   header), so most of the time you only need to touch the per-question
   fields.
5. Press **Enter** (or "Finish question") to assemble the crop(s), save the
   PNG, and append the metadata record.
   - Saving an **English** record auto-flips Language to **Hindi** and keeps
     Question Number / Id / Correct Answer filled in, since the Hindi block
     for the same question follows immediately in the paper — just draw its
     box and press Enter again.
   - Saving a **Hindi** record flips Language back to **English** and clears
     those three fields, ready for the next question.
   - Press **L** any time to toggle language manually if your paper doesn't
     follow that order.

Every save is immediate (one PNG + one JSONL line per question) — you can
stop at any point; progress and panel values resume automatically next
launch.

## Shortcuts

(active while the page canvas has keyboard focus — click on the page canvas,
or any navigation button, to restore focus; typing in a side-panel field
never triggers these)

| Key | Action |
|---|---|
| `←` / `→` | Previous / next page |
| `+` / `-` | Zoom in / out |
| `A` | Add the currently drawn box to this question |
| `U` | Undo the last added crop |
| `Escape` | Clear all crops for the current question |
| `L` | Toggle English / Hindi |
| `Enter` | Finish & save the current question |
| `G` | Jump to a specific page |

## Output layout

```
mathtypes_v0.2.0/annotations/<paper_key>/
├── images/<id>.png
├── questions.jsonl      # one JSON object per line, appended per question
└── .state.json           # resumable UI state (last page, panel values, counter)
```

Unlike `datasets/jee_practice_books` (gitignored), `datasets/csir_net_math_papers`
is currently untracked-but-not-ignored — decide whether to commit the source
PDFs and the derived `annotations/csir_net_*` crops, or add them to
`.gitignore`, before your first commit.

## Record schema (`questions.jsonl`, one line per question per language)

```json
{
  "schema_version": "1.0.0",
  "id": "csir_net_2024_0003_en",
  "seq": 3,
  "image_filename": "csir_net_2024_0003_en.png",
  "image_path": "annotations/csir_net_2024/images/csir_net_2024_0003_en.png",
  "paper": "csir_net_2024",
  "paper_title": "CSIR-NET Mathematical Sciences — 25 Jul 2024",
  "source_pdf": "MATHEMATICAL SCIENCES 25JUL24.pdf",
  "year": 2024,
  "question_number": "3",
  "question_id": "56295478",
  "language": "English",
  "correct_answer": "2",
  "question_type": "MCQ",
  "option_shuffling": false,
  "display_question_number": true,
  "is_question_mandatory": false,
  "calculator": true,
  "response_time": "N.A",
  "think_time": "N.A",
  "minimum_instruction_time": "0",
  "single_line_question_option": false,
  "option_orientation": "Vertical",
  "allowed_progression": true,
  "number_of_replay": "999",
  "play_on_load": false,
  "control_enable": true,
  "replay_interval_seconds": "0",
  "allow_volume_control": false,
  "correct_marks": "2",
  "wrong_marks": "0.5",
  "notes": "",
  "pages": [4],
  "num_crops": 1,
  "crops": [{"page": 4, "bbox_px": [x0, y0, x1, y1]}],
  "render_dpi": 200,
  "image_size": [1200, 420],
  "annotator": "writer.arka@gmail.com",
  "created_at": "2026-08-11T12:00:00+00:00"
}
```

- `pages` / `crops[].page` are **1-indexed PDF page numbers**.
- `crops[].bbox_px` are pixel coordinates in the page rendered at
  `render_dpi` — a PNG can always be regenerated from `crops` + `render_dpi`
  alone.
- `id` / `seq` are assigned by a flat per-paper counter (not derived from
  `question_number`, which isn't guaranteed unique across sections) — every
  finished record, English or Hindi, consumes the next `seq`.
- English and Hindi versions of the same question are two separate records
  sharing the same `question_number`, `question_id`, and `correct_answer`
  but with different `id`/`seq`/`language`/crops.
