# exam_annotator

One Tkinter tool that drives question-paper annotation for two splits:

- **`eval`** -- the held-out evaluation set: Oxford TMUA, CMI Entrance
  MSc/PhD, Cambridge STEP II/III, Brazilian ITA, Brazilian IME, and CSIR-NET
  Mathematical Sciences (folded in from `csir_net_annotator/`).
- **`train`** -- the disjoint, older PYQ corpus the MathTypes **type registry
  is built from**. Same six exams at earlier years, plus JEE Advanced
  2012-2016, which appears in the training split only.

A paper's `split` lives on its `PaperInfo` in `papers.py` and decides, with
no further ceremony, which output root its records land in. See
**Splits** below.

It generalizes `csir_net_annotator/`: a single canvas shows either the
question PDF or the solution PDF (`Tab` switches; each keeps its own page,
zoom, and scroll position), the right panel is a lean eval-focused schema
(the ~18 exam-delivery-software fields from the CSIR-NET tool are dropped),
and solutions with no PDF at all (Brazilian ITA/IME 2ª fase) are captured as
pasted Windows-Snip clipboard images instead.

## Splits

The registry-building corpus and the evaluation corpus must never mix. Three
things keep them apart:

1. **Separate output roots.** `split` selects the root rather than inserting
   a path segment, so no already-annotated eval record moved when the
   training split was added:

   ```
   eval  -> mathtypes_v0.2.0/annotations/<exam>/<paper_key>/
   train -> mathtypes_v0.2.0/annotations_training/<exam>/<paper_key>/
   ```

   `csir_net_eval/data.py`, `exam_eval/config.py` and `pipeline/config.py`
   all resolve against the eval root, and every record's embedded
   `image_path` still reads `annotations/...` exactly as before.

2. **`train_`-prefixed paper keys**, so a record id says which split it came
   from wherever it ends up (`train_cmi_2015_0007` vs `cmi_2022_0007`).

3. **One split per manifest.** `export.py` defaults to `--split eval`; it
   never exports both at once, because with both registries in one `PAPERS`
   dict an all-splits default would quietly fold training records into the
   eval manifest.

Disjointness is by year, and was checked against the PDFs rather than
assumed:

| Exam | train | eval |
|---|---|---|
| Oxford TMUA | 2016-2018 + early specimen | 2019-2023 |
| CMI Entrance | 2015-2019 | 2022-2026 |
| Brazilian ITA | 2015-2019 | 2022-2026 |
| Brazilian IME | 2012/13-2017/18 | 2019/20-2025/26 |
| Cambridge STEP | -- | 2020-2025 |
| CSIR-NET | 26 Nov 2020, 16 Feb 2022, 7 Jun 2023 | 2024, 2025 annotated |
| JEE Advanced | 2012-2016 | `datasets/mmjee_eval/` 2019-2025 (other runner) |

**One open risk on CSIR-NET.** The eval registry still declares
`csir_net_2021`, `csir_net_2022` and `csir_net_2023`, whose PDFs are no
longer on disk and which have no records. `csir_net_2022` is the 16 Feb 2022
sitting and `csir_net_2023` the June 2023 sitting -- both would collide head
on with training papers. Nothing is contaminated today (only 2024 and 2025
carry eval records), but resolve this before re-collecting either.

## Install

```
pip install -r requirements.txt
```

## Workflow

1. **`python verify_registry.py`** -- run this first, always. Confirms every
   PDF path in `papers.py` resolves and prints page-1 text for each, so
   ambiguous Brazilian filenames (a gabarito with no year, a stray space, a
   near-duplicate pair) can be eyeballed against real content before any
   annotation happens. Writes `registry_verified.json`.

2. **`python migrate_csir.py --dry-run`** then **`--apply`** -- one-time:
   folds the 480 existing CSIR-NET records (schema 1.0.0, from
   `csir_net_annotator/`) into this tool's schema 2.0.0 and nested layout,
   without re-annotating anything. See the module docstring for the exact
   field mapping.

3. **`python app.py --paper <key>`** -- annotate. Omit `--paper` to get a
   picker listing all paper keys grouped by split and exam. `--page N` jumps
   to a 1-indexed question-PDF page; omitted, it resumes wherever you left
   off.

   `--split train` (or `eval`) filters the picker. It never overrides where
   records go -- the paper's own `split` decides that -- but passing
   `--paper X --split Y` when they disagree is refused rather than silently
   honoured, since being wrong about which split you are annotating is the
   one mistake that contaminates the boundary.

   ```
   python app.py --split train                    # pick from training papers
   python app.py --paper train_csir_net_07jun2023
   ```

4. **`python coverage.py --exam <exam>`** (or `--paper <key>`, `--split
   <split>`, or no filter for everything) -- run after finishing a paper. Flags question-number
   gaps/duplicates, missing answers on non-proof questions, missing solution
   crops, rushed-looking records (very short duration or many undos), and
   any record whose source PDF hash no longer matches the file on disk.

5. **`python export.py`** -- merges the eval papers' `questions.jsonl` into
   `datasets/exam_eval_manifest.{csv,jsonl}`, split into `_nonproof` (scoreable
   now) and `_proof` (held aside as the seed corpus for step-checkable proof
   verification -- not scored yet). `--split train` writes the parallel
   `datasets/exam_train_manifest.*` instead; one split per run, never both.

## Shortcuts (canvas must have keyboard focus)

| Key | Action |
|---|---|
| `←` / `→` | previous / next page (active document) |
| `+` / `-` | zoom in/out (active document) |
| `Tab` | switch between question PDF and solution PDF |
| `A` | add the currently drawn box to this question |
| `U` | undo the last added crop (from the active document) |
| `V` | paste a solution image from the clipboard (Windows Snip) |
| `P` | toggle "Is proof / show that" |
| `Escape` | clear all crops/pastes for the current question |
| `Enter` | finish & save the current question |
| `L` | toggle language (only shown for bilingual papers, e.g. CSIR-NET) |
| `G` | jump to a specific page (active document) |

## Layout on disk

```
mathtypes_v0.2.0/annotations/<exam>/<paper_key>/           # split: eval
mathtypes_v0.2.0/annotations_training/<exam>/<paper_key>/  # split: train
    images/<id>.png              question crop
    images/<id>_soln.png         solution crop (when present)
    questions.jsonl              one record per question
    events.jsonl                 append-only session telemetry
    .state.json                  resumable UI state + answer key
```

## Papers with questions and solutions in ONE PDF

Several training papers carry both questions and worked solutions in a
single file. `PaperInfo.question_page_range` / `.solution_page_range`
(1-indexed, inclusive) declare where each lives, and they come in two
shapes:

**Blocked** -- all questions, then all solutions. The CSIR-NET Anand
Institute transcriptions:

| paper | questions | solutions |
|---|---|---|
| `train_csir_net_26nov2020` | 1-19 | 20-39 |
| `train_csir_net_07jun2023` | 1-19 | 20-43 |
| `train_csir_net_16feb2022` | official NTA PDF (whole file) | transcription (whole file) |

**Interleaved** (`interleaved_solutions=True`) -- each question is followed
immediately by its own `Ans.` and `Sol.`, so both panes read the *same*
span. All six JEE Advanced 2012-2014 papers:

| paper | span | booklet |
|---|---|---|
| `train_jee_adv_2012_p1` | 23-36 | IITJEE-Solutions-...-Paper-1-E.pdf |
| `train_jee_adv_2012_p2` | 23-33 | IITJEE-Solutions-...-Paper-2-E.pdf |
| `train_jee_adv_2013_p1` | 27-45 | Paper-1-Solutions-...-2013.pdf (Code 3) |
| `train_jee_adv_2013_p2` | 38-53 | Paper-2-Solutions-...-2013.pdf (Code 3) |
| `train_jee_adv_2014_p1` | 37-57 | ...-2014-Solution-Paper-1-Code-8.pdf |
| `train_jee_adv_2014_p2` | 45-65 | ...-2014-Solution-Paper-2.pdf (Code 2) |

Overlapping spans are a transposed-range error in the blocked shape and
normal in the interleaved one, so `verify_registry.py` rejects an overlap
*unless* `interleaved_solutions` is set, and prints an explicit
"interleaved" line when it is.

### Why JEE Advanced 2012-2014 use the solutions booklet as their question source

JEE Advanced printed each paper in several **codes that permute question
order**. For 2012, 2013 and 2014 the question paper collected in
`datasets/training_data/jee_adv/` and the solutions booklet collected for it
are different codes, so question N in one is not question N in the other:

| paper | question paper | solutions booklet |
|---|---|---|
| 2014 P1 | `2014_1.pdf` = Code 1 | Resonance = **Code 8** |
| 2014 P2 | `2014_2.pdf` = Code 1 | Resonance = **Code 2** |
| 2013 P1 | `2013_1.pdf` (scan) | Resonance = **Code 3** |
| 2013 P2 | `2013_2.pdf` (scan) | Resonance = **Code 3** |
| 2012 P1/P2 | scans | booklet carries an all-codes key |

Pairing them attaches the wrong solution to every question. All six are
therefore registered from the **solutions booklet alone**, which reprints
each question in full before solving it -- one file supplies both panes and
the pairing is consistent by construction. `2012_*.pdf`, `2013_*.pdf` and
`2014_*.pdf` are deliberately **not referenced by any entry**.

The `question_number` recorded for these six is the **booklet's** numbering,
not that of any question paper in the folder.

Every span is PART III - MATHEMATICS and was confirmed against the PDF: by
text where there is a text layer, and by rendering pages where there is not
(both 2013 booklets are pure scans with no extractable text). Note that in
2013 Paper 2 the `PART - III MATHEMATICS` banner starts **mid-page** on p38,
so p38 is inside the span.

**2015 and 2016 keep the ordinary pairing** (question paper + separate
solutions PDF). Their question papers print no code at all -- 2016's are the
clean official typeset release opening straight at "PART I : PHYSICS", and
2015's covers read only "JEE (ADVANCED) 2015" -- and the 2016 FIITJEE
solutions declare no code either, so there is no mismatch of this kind to
correct. The 2015 booklets do declare Code 1 (P1) and Code 5 (P2); if a
question there ever fails to line up with its solution, move those two
entries into `_JEE_SELF_CONTAINED` as well.

## Known state of the source PDFs (as of Sept 2026)

`datasets/oxford_tmua/`, `datasets/cmi_entrance_msc_phd/`,
`datasets/brazil_ita/`, `datasets/brazil_ime/` and
`datasets/cambridge_step_ii_iii/` are **empty**, and the 2021-2023 CSIR-NET
papers are gone from `datasets/csir_net_math_papers/`. 52 of 54 eval papers
therefore have at least one missing source PDF; only `csir_net_2024` and
`csir_net_2025` are intact.

The eval annotations themselves are fine -- all 1073 records and their PNGs
are on disk and tracked. What is lost is the provenance chain: for those
papers `coverage.py` cannot run its sha256 staleness check, and crops cannot
be re-rendered at a different DPI, until the PDFs are restored. Both tools
report this rather than crashing on it (`coverage.py` lists it as "source PDF
no longer on disk"). Every **training** PDF resolves.

## Anti-redo design

Two things exist purely so an annotation is never redone:

- **Crops store both raster pixels (`bbox_px`, at `render_dpi`) and PDF
  points (`bbox_pdf`, 72dpi user space).** Any crop can be regenerated at a
  different DPI without reopening the GUI.
- **`events.jsonl` + per-record `telemetry`** (duration, undo count, pages
  visited) reconstruct *how* a record was produced, so `coverage.py` can
  flag a suspect batch (rushed, over-corrected, or annotated against a
  source PDF that has since changed) without anyone re-examining every PDF
  by hand.

Bulk answer-key paste (`Paste answer key...` button) works the same way:
every record's `answer_source` field (`bulk_key` | `manual` | `none`) makes
a bad paste traceable to exactly the records it affected.

## Record schema (`schema_version: "2.0.0"`)

See `storage.py` for the full field list and `papers.py` for the `PaperInfo`
registry of both splits. Fields added alongside the training split:

- `split` -- `"eval"` or `"train"`, copied from the paper.
- `image_path` -- now derived from the storage root, so it reads
  `annotations/...` for eval and `annotations_training/...` for train and
  cannot drift from the real output directory.
- `provenance.question_page_range` / `.solution_page_range` --  the declared
  spans, or `null`; `provenance.shared_question_solution_pdf` records whether
  both panes read one file, and `provenance.interleaved_solutions` whether
  that file interleaves each solution with its question. A crop stays
  re-derivable from the record alone, without consulting `papers.py`. Proof/"show that" questions (`is_proof: true`)
have no `correct_answer` and are exported separately by `export.py` rather
than scored by the existing `\boxed{}`-regex eval path.

## Why `pdf_render.py` / `assemble.py` are copied, not shared

`csir_net_annotator/` and `annotations_tool/` both use flat sibling imports
(`from pdf_render import ...`) run from their own directory. Converting
those two ~50-line files into a shared package would mean editing
`csir_net_annotator/`, which is being retired via `migrate_csir.py` rather
than modified. Duplicating two small, stable files is cheaper than that
refactor.

See `datasets/global_analysis/` for how these five exams were selected, and
the plan at the time this tool was built for the full annotation-order
rationale and the CSIR-NET hard-subset findings that motivated
`csir_net_eval`'s token-budget and run-tag changes.
