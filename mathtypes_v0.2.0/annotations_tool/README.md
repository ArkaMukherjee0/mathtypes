# MathTypes v0.2.0 — Annotation Tool

Stage 1 of the MathTypes v0.2.0 pipeline (JEE Advanced, Wiley + Cengage practice
books): a tkinter GUI to locate solved problems ("Illustrations") page by page,
draw one bounding box per column/page a problem spans, and save the stacked
result as a PNG with structured metadata. This tool only does image
extraction + metadata — MathTypes step-level annotation (registry/verifier in
`../../mathtypes/`) is a later stage and is intentionally not wired in here.

## Setup

```
pip install -r requirements.txt
```

Needs PyMuPDF (`fitz`) to rasterize PDF pages — it renders both the vector-text
Wiley PDF and the scanned Cengage PDFs uniformly. If a PyMuPDF wheel isn't
available for your Python version, swap `pdf_render.py` for a
[`pypdfium2`](https://pypi.org/project/pypdfium2/)-backed implementation behind
the same `PageRenderer` interface (`render(page_index) -> PIL.Image`,
`page_count`, `close()`).

## Running

```
python app.py --book wiley_objective --page 25
python app.py                                    # prompts for a book, resumes last page
```

`--book` is one of the keys in `books.py` (`wiley_objective`, `cengage_algebra`,
`cengage_calculus`, `cengage_coordinate_geometry`, `cengage_trigonometry`,
`cengage_vectors_3d`). Omit `--page` to resume where you left off for that book
(tracked in `.state.json`); omit `--book` to get a picker dialog.

## Workflow

1. Fill in **Chapter** and **Topic** in the side panel (Chapter persists across
   problems until you edit it; Topic is meant to be re-entered per problem but
   also persists as a starting point).
2. Click-drag on the page to draw a box around a solved problem ("Illustration
   N.M ... Solution:" / "Sol."). Skip practice-only blocks ("Your Turn",
   "Concept Application Exercise") — those have no worked solution.
3. Press **A** (or the "Add crop" button) to commit the box — it turns green
   and appears in the thumbnail strip.
4. If the problem continues in the next column or on the next page, navigate
   there (arrow keys) and draw + add another box — crops accumulate across
   pages until you finish the problem.
5. Fill in **Question type**, **Has figure**, **Problem label** (e.g.
   "Illustration 1.12"), and **Notes** as needed.
6. Press **Enter** (or "Finish problem") to assemble all crops into one PNG
   (stacked top-to-bottom), save it, and append the metadata record. The PNG
   is written before the JSONL line, so a crash never leaves a dangling
   record.

Every save is immediate (one PNG + one JSONL line per problem) — you can stop
at any point; progress and panel values resume automatically next launch.

## Shortcuts

(active while the page canvas has keyboard focus — click on the page canvas,
or any navigation button, to restore focus; typing in a side-panel field
never triggers these)

| Key | Action |
|---|---|
| `←` / `→` | Previous / next page |
| `+` / `-` | Zoom in / out |
| `A` | Add the currently drawn box to this problem |
| `U` | Undo the last added crop |
| `Escape` | Clear all crops for the current problem |
| `Enter` | Finish & save the current problem |
| `G` | Jump to a specific page |

## Output layout

```
mathtypes_v0.2.0/annotations/<book_key>/
├── images/<id>.png
├── annotations.jsonl   # one JSON object per line, appended per problem
└── .state.json          # resumable UI state (last page, panel values, ID counters)
```

`annotations/` is git-ignored (derived from licensed source PDFs).

## Record schema (`annotations.jsonl`, one line per problem)

```json
{
  "schema_version": "0.2.0",
  "id": "wiley_objective_ch01_0001",
  "image_filename": "wiley_objective_ch01_0001.png",
  "image_path": "annotations/wiley_objective/images/wiley_objective_ch01_0001.png",
  "book": "wiley_objective",
  "book_title": "Wiley Objective — Problems in Mathematics for JEE",
  "source_pdf": "wiley_problems_in_mathematics.pdf",
  "chapter": "Sets, Relations and Functions",
  "topic": "Modulus & Inequalities",
  "problem_label": "Illustration 1.12",
  "question_type": "Subjective",
  "has_figure": false,
  "notes": "",
  "pages": [25, 26],
  "num_crops": 2,
  "crops": [
    {"page": 25, "bbox_px": [x0, y0, x1, y1]},
    {"page": 26, "bbox_px": [x0, y0, x1, y1]}
  ],
  "render_dpi": 200,
  "image_size": [1817, 940],
  "annotator": "writer.arka@gmail.com",
  "created_at": "2026-07-18T12:00:00+00:00"
}
```

- `pages` / `crops[].page` are **1-indexed PDF page numbers**.
- `crops[].bbox_px` are pixel coordinates in the page rendered at `render_dpi`
  — a PNG can always be regenerated from `crops` + `render_dpi` alone.
- `id` chapter numbers are assigned by **first-seen order of the Chapter text**
  per book (tracked in `.state.json`'s `chapter_order`), not parsed from the
  free-text `problem_label` — this is more robust than regex-parsing labels
  like "Illustration 1.12", since label formatting varies and isn't required
  to be filled consistently.
