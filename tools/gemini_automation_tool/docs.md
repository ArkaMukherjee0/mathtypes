The workflow for each new problem is:

- **Step 1** — You already have the raw solution from GPT-5.4.

- **Step 2** — Generate the Gemini prompt:

```bash
python annotation_pipeline.py prompt problem.json --out prompt.md
```

This injects the current registry into the prompt template so Gemini always sees the latest types. Copy-paste prompt.md into Gemini 3.1 Pro chat.

- **Step 3** — Save Gemini's JSON output to a file, then ingest:

```bash
python annotation_pipeline.py ingest gemini_output.json
```

This validates the annotation, saves it to annotations/, and if Gemini proposed new types, stages them for your review (printed to terminal with full details).

Inspect, then merge:

```bash
python annotation_pipeline.py merge staging/PROBLEM_ID_new_types.json --cleanup
```

Or skip the review step with `--auto-merge` once you trust Gemini's proposals.

- **Step 4** — Regenerate docs and graph:

```bash
python generate_docs.py
python draw_dependency_graph.py
```