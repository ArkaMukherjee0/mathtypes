"""Multi-exam question-paper annotator -- one Tkinter app driving all six
exams (Oxford TMUA, CMI Entrance MSc/PhD, Cambridge STEP II/III, Brazilian
ITA, Brazilian IME, CSIR-NET Mathematical Sciences).

Generalizes csir_net_annotator/app.py: a single canvas shows either the
question PDF or the solution PDF (Tab switches; each keeps its own page,
zoom, and scroll position), the right panel is a lean eval-focused schema
(the ~18 exam-software fields from the CSIR-NET tool are dropped), and
solutions with no PDF at all (Brazilian ITA/IME) are captured as pasted
Windows-Snip clipboard images instead.

Usage:
    python app.py --paper cmi_2022 --page 1
    python app.py                          # prompts for a paper, resumes last page

Shortcuts (active while the page canvas has keyboard focus):
    Left/Right   previous/next page (active document)
    +/-          zoom in/out (active document)
    Tab          switch between question PDF and solution PDF
    A            add the currently drawn box to this question
    U            undo the last added crop (from the active document)
    V            paste a solution image from the clipboard (Windows Snip)
    P            toggle "Is proof / show that" for this question
    Escape       clear all crops/pastes for the current question
    Enter        finish & save the current question
    L            toggle language (only shown for bilingual papers, e.g. CSIR-NET)
    G            jump to a specific page (active document)
"""

import argparse
import sys
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from PIL import Image, ImageGrab, ImageTk

import answer_keys
from assemble import Crop, crop_piece, px_to_pdf, stack_images
from papers import PAPERS, SPLITS, get_paper
from pdf_render import PageRenderer
from storage import PaperStorage, SessionTimer, new_session_id, now_iso, pdf_provenance

TOOL_VERSION = "0.1.0"
ANNOTATOR_EMAIL = "writer.arka@gmail.com"

QUESTION_TYPES = ["MCQ", "MSQ", "Numerical", "Subjective", "Proof", "Matching", "TrueFalse"]
ANSWER_FORMATS = ["SingleLetter", "MultiLetter", "Number", "Expression", "None"]
SUBJECTS = ["Mathematics", "Physics", "Chemistry"]

BASE_DISPLAY_WIDTH = 900
ZOOM_STEP = 0.15
ZOOM_MIN = 0.4
ZOOM_MAX = 3.0
MIN_DRAG_PX = 4  # smaller drags are treated as accidental clicks, not boxes

DOC_BORDER_COLOR = {"question": "#2b6cb0", "solution": "#8e44ad"}
DOC_LABEL = {"question": "QUESTION PDF", "solution": "SOLUTION PDF"}


class DocView:
    """Per-document viewing state: which page/zoom/scroll a PDF pane is at.
    `renderer` is None for a paper with no solution PDF (Brazilian ITA/IME) --
    that pane shows a placeholder and only accepts clipboard pastes.

    `page_range` is a 1-indexed inclusive (first, last) span, or None for the
    whole PDF. It exists for papers that carry questions and solutions in one
    file (the CSIR-NET training transcriptions): both panes then share a
    single renderer and each is confined to its own span, so paging in the
    question pane can never wander into the solutions. Navigation is clamped
    to the span rather than the PDF being cropped, so a mis-stated range only
    limits paging -- it can never corrupt a saved crop."""

    def __init__(self, name: str, renderer, page_range=None):
        self.name = name
        self.renderer = renderer
        self.zoom = 1.0
        self.display_scale = 1.0
        self.scroll_x = 0.0
        self.scroll_y = 0.0

        self.page_range = page_range
        if renderer is None:
            self.first_index = self.last_index = 0
        elif page_range:
            first, last = page_range
            self.first_index = max(0, min(first - 1, renderer.page_count - 1))
            self.last_index = max(self.first_index, min(last - 1, renderer.page_count - 1))
        else:
            self.first_index, self.last_index = 0, renderer.page_count - 1
        self.page_index = self.first_index

    @property
    def is_ranged(self) -> bool:
        return self.page_range is not None

    def clamp(self, page_index: int) -> int:
        return max(self.first_index, min(page_index, self.last_index))


class AnnotatorApp:
    def __init__(self, root: tk.Tk, paper_key: str, start_page_1idx=None):
        self.root = root
        self.paper = get_paper(paper_key)
        self.storage = PaperStorage(self.paper.exam, paper_key, self.paper.split)
        is_fresh_paper = not self.storage.state_path.exists()
        self.state = self.storage.load_state()
        if is_fresh_paper:
            self.state["language"] = self.paper.languages[0]
            if not self.state.get("marks"):
                self.state["marks"] = self.paper.default_marks
            self.state["negative_marks"] = self.paper.default_negative_marks
        elif self.state.get("language") not in self.paper.languages:
            self.state["language"] = self.paper.languages[0]

        q_renderer = PageRenderer(self.paper.question_pdf)
        # One PDF holding both questions and solutions (the CSIR-NET training
        # transcriptions) shares a single renderer: two PageRenderers over the
        # same file would double the page cache and re-rasterize every page
        # twice on each Tab.
        self._shared_renderer = (
            self.paper.solution_pdf is not None
            and self.paper.solution_pdf == self.paper.question_pdf
        )
        if self.paper.solution_pdf is None:
            s_renderer = None
        elif self._shared_renderer:
            s_renderer = q_renderer
        else:
            s_renderer = PageRenderer(self.paper.solution_pdf)

        self.docs = {
            "question": DocView("question", q_renderer, self.paper.question_page_range),
            "solution": DocView("solution", s_renderer, self.paper.solution_page_range),
        }
        self.active = "question"
        q_doc, s_doc = self.docs["question"], self.docs["solution"]
        if start_page_1idx is not None:
            q_doc.page_index = q_doc.clamp(start_page_1idx - 1)
        else:
            q_doc.page_index = q_doc.clamp(self.state.get("last_page_index", q_doc.first_index))
        if s_renderer is not None:
            s_doc.page_index = s_doc.clamp(
                self.state.get("last_solution_page_index", s_doc.first_index)
            )

        self.session_id = new_session_id()
        self.timer = SessionTimer()

        self.current_crops: "list[Crop]" = []  # question-doc crops only
        # solution capture is an ordered mix of PDF crops and clipboard pastes:
        # ("crop", Crop) | ("clip", PIL.Image)
        self.solution_pieces: "list[tuple]" = []

        self.pending_box_display = None
        self.pending_rect_id = None
        self.drag_start = None
        self.thumb_photo_refs: "list[ImageTk.PhotoImage]" = []
        self._autofilling = False
        self.answer_source = "none"

        self._build_ui()
        self._bind_shortcuts()
        self._load_panel_from_state()
        self.render_page()
        self.refresh_thumbnails()
        self.canvas.focus_set()

        self.storage.log_event(self.session_id, "session_start", {"paper": paper_key})

    # ---- UI construction ----

    def _build_ui(self):
        self.root.title(f"Exam Annotator — {self.paper.title}")
        self.root.geometry("1560x1000")

        main = ttk.Frame(self.root)
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main)
        left.pack(side="left", fill="both", expand=True)

        nav = ttk.Frame(left)
        nav.pack(side="top", fill="x")
        self.doc_label_var = tk.StringVar()
        ttk.Label(nav, textvariable=self.doc_label_var, font=("", 10, "bold")).pack(side="left", padx=(4, 12))
        ttk.Button(nav, text="< Prev", command=self.prev_page).pack(side="left", padx=2, pady=2)
        ttk.Button(nav, text="Next >", command=self.next_page).pack(side="left", padx=2, pady=2)
        self.page_label_var = tk.StringVar()
        ttk.Label(nav, textvariable=self.page_label_var).pack(side="left", padx=10)
        ttk.Button(nav, text="Go to page... (G)", command=self.prompt_jump_to_page).pack(side="left", padx=2)
        ttk.Button(nav, text="Zoom -", command=lambda: self.adjust_zoom(-ZOOM_STEP)).pack(side="left", padx=(20, 2))
        ttk.Button(nav, text="Zoom +", command=lambda: self.adjust_zoom(ZOOM_STEP)).pack(side="left", padx=2)
        self.zoom_label_var = tk.StringVar()
        ttk.Label(nav, textvariable=self.zoom_label_var).pack(side="left", padx=6)
        ttk.Button(nav, text="Switch doc (Tab)", command=self.switch_doc).pack(side="left", padx=(20, 2))

        canvas_frame = ttk.Frame(left)
        canvas_frame.pack(side="top", fill="both", expand=True)
        self.canvas = tk.Canvas(canvas_frame, bg="gray80", highlightthickness=3, takefocus=1)
        vbar = ttk.Scrollbar(canvas_frame, orient="vertical", command=self.canvas.yview)
        hbar = ttk.Scrollbar(canvas_frame, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=vbar.set, xscrollcommand=hbar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vbar.grid(row=0, column=1, sticky="ns")
        hbar.grid(row=1, column=0, sticky="ew")
        canvas_frame.rowconfigure(0, weight=1)
        canvas_frame.columnconfigure(0, weight=1)

        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        thumbs = ttk.Frame(left)
        thumbs.pack(side="bottom", fill="x", pady=4)
        self.q_thumb_frame = ttk.LabelFrame(thumbs, text="Question crops")
        self.q_thumb_frame.pack(side="top", fill="x", pady=(0, 4))
        self.s_thumb_frame = ttk.LabelFrame(thumbs, text="Solution crops")
        self.s_thumb_frame.pack(side="top", fill="x")

        self._build_panel(main)

    def _build_panel(self, main):
        panel_outer = ttk.Frame(main, width=380)
        panel_outer.pack(side="right", fill="y")
        panel_outer.pack_propagate(False)

        ttk.Label(panel_outer, text=self.paper.title, wraplength=360, font=("", 10, "bold")).pack(
            anchor="w", padx=8, pady=(8, 4)
        )
        if self.paper.solution_pdf is None:
            ttk.Label(
                panel_outer,
                text=f"No solution PDF for this paper. Use 'Paste solution from clipboard' below.\n"
                     f"Reference: {self.paper.solution_source_url or '(none)'}",
                wraplength=360, foreground="#8e44ad",
            ).pack(anchor="w", padx=8, pady=(0, 4))
        if self.paper.subject_filter:
            ttk.Label(
                panel_outer,
                text="This paper covers multiple subjects. Annotate mathematics questions only -- "
                     "skip physics/chemistry/Portuguese/English pages.",
                wraplength=360, foreground="#b7791f",
            ).pack(anchor="w", padx=8, pady=(0, 4))

        panel_canvas = tk.Canvas(panel_outer, highlightthickness=0)
        vscroll = ttk.Scrollbar(panel_outer, orient="vertical", command=panel_canvas.yview)
        panel_canvas.configure(yscrollcommand=vscroll.set)
        panel_canvas.pack(side="left", fill="both", expand=True)
        vscroll.pack(side="right", fill="y")

        panel = ttk.Frame(panel_canvas)
        panel_window = panel_canvas.create_window((0, 0), window=panel, anchor="nw")

        def _on_panel_configure(_e):
            panel_canvas.configure(scrollregion=panel_canvas.bbox("all"))

        def _on_canvas_configure(e):
            panel_canvas.itemconfig(panel_window, width=e.width)

        panel.bind("<Configure>", _on_panel_configure)
        panel_canvas.bind("<Configure>", _on_canvas_configure)
        panel_canvas.bind_all("<MouseWheel>", lambda e: panel_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units"))

        def labeled_entry(parent, label, var):
            ttk.Label(parent, text=label).pack(anchor="w", padx=8, pady=(6, 0))
            entry = ttk.Entry(parent, textvariable=var)
            entry.pack(fill="x", padx=8)
            return entry

        ttk.Label(panel, text="Per-question", font=("", 9, "bold")).pack(anchor="w", padx=8, pady=(8, 0))

        self.question_number_var = tk.StringVar()
        labeled_entry(panel, "Question Number", self.question_number_var)
        self.question_number_var.trace_add("write", self._on_question_number_change)

        ttk.Label(panel, text="Question Type").pack(anchor="w", padx=8, pady=(6, 0))
        self.question_type_var = tk.StringVar(value=QUESTION_TYPES[0])
        ttk.Combobox(panel, textvariable=self.question_type_var, values=QUESTION_TYPES).pack(fill="x", padx=8)

        ttk.Label(panel, text="Answer Format").pack(anchor="w", padx=8, pady=(6, 0))
        self.answer_format_var = tk.StringVar(value=ANSWER_FORMATS[0])
        ttk.Combobox(panel, textvariable=self.answer_format_var, values=ANSWER_FORMATS).pack(fill="x", padx=8)

        self.is_proof_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            panel, text="Is proof / \"show that\" (no fixed answer) (P)",
            variable=self.is_proof_var, command=self._on_is_proof_toggle,
        ).pack(anchor="w", padx=8, pady=(8, 0))

        self.correct_answer_var = tk.StringVar()
        self.correct_answer_entry = labeled_entry(panel, "Correct Answer", self.correct_answer_var)
        self.correct_answer_var.trace_add("write", self._on_correct_answer_change)
        self.answer_source_label_var = tk.StringVar(value="")
        ttk.Label(panel, textvariable=self.answer_source_label_var, foreground="#666", font=("", 8)).pack(
            anchor="w", padx=8
        )

        ttk.Button(panel, text="Paste answer key...", command=self.prompt_answer_key).pack(fill="x", padx=8, pady=(4, 0))

        ttk.Separator(panel).pack(fill="x", padx=8, pady=10)
        ttk.Label(panel, text="Format (persists across questions)", font=("", 9, "bold")).pack(anchor="w", padx=8)

        ttk.Label(panel, text="Subject").pack(anchor="w", padx=8, pady=(6, 0))
        self.subject_var = tk.StringVar(value=SUBJECTS[0])
        ttk.Combobox(panel, textvariable=self.subject_var, values=SUBJECTS, state="readonly").pack(fill="x", padx=8)

        self.topic_var = tk.StringVar()
        labeled_entry(panel, "Topic", self.topic_var)

        self.marks_var = tk.StringVar()
        labeled_entry(panel, "Marks", self.marks_var)

        self.negative_marks_var = tk.StringVar()
        labeled_entry(panel, "Negative Marks", self.negative_marks_var)

        if len(self.paper.languages) > 1:
            ttk.Label(panel, text="Language").pack(anchor="w", padx=8, pady=(6, 0))
            self.language_var = tk.StringVar(value=self.paper.languages[0])
            lang_frame = ttk.Frame(panel)
            lang_frame.pack(fill="x", padx=8)
            for lang in self.paper.languages:
                ttk.Radiobutton(lang_frame, text=lang, value=lang, variable=self.language_var).pack(side="left")
        else:
            self.language_var = tk.StringVar(value=self.paper.languages[0])

        ttk.Separator(panel).pack(fill="x", padx=8, pady=10)

        self.has_figure_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(panel, text="Has figure", variable=self.has_figure_var).pack(anchor="w", padx=8)

        ttk.Label(panel, text="Notes").pack(anchor="w", padx=8, pady=(6, 0))
        self.notes_text = tk.Text(panel, height=4, wrap="word")
        self.notes_text.pack(fill="x", padx=8)

        ttk.Separator(panel).pack(fill="x", padx=8, pady=10)

        btns = ttk.Frame(panel)
        btns.pack(fill="x", padx=8)
        ttk.Button(btns, text="Add crop (A)", command=self.add_crop).pack(fill="x", pady=2)
        ttk.Button(btns, text="Undo last (U)", command=self.undo_crop).pack(fill="x", pady=2)
        ttk.Button(btns, text="Paste solution from clipboard (V)", command=self.paste_clipboard).pack(fill="x", pady=2)
        ttk.Button(btns, text="Clear question (Esc)", command=self.clear_question).pack(fill="x", pady=2)
        if len(self.paper.languages) > 1:
            ttk.Button(btns, text="Toggle language (L)", command=self.toggle_language).pack(fill="x", pady=2)
        ttk.Button(btns, text="Finish question (Enter)", command=self.finish_question).pack(fill="x", pady=(10, 2))

        ttk.Separator(panel).pack(fill="x", padx=8, pady=10)
        self.status_var = tk.StringVar()
        ttk.Label(panel, textvariable=self.status_var, wraplength=360, foreground="#227744").pack(
            anchor="w", padx=8, pady=(0, 12)
        )
        self._update_status()
        self._update_proof_state()

    def _bind_shortcuts(self):
        c = self.canvas
        c.bind("<Left>", lambda e: self.prev_page())
        c.bind("<Right>", lambda e: self.next_page())
        c.bind("<plus>", lambda e: self.adjust_zoom(ZOOM_STEP))
        c.bind("<equal>", lambda e: self.adjust_zoom(ZOOM_STEP))
        c.bind("<KP_Add>", lambda e: self.adjust_zoom(ZOOM_STEP))
        c.bind("<minus>", lambda e: self.adjust_zoom(-ZOOM_STEP))
        c.bind("<KP_Subtract>", lambda e: self.adjust_zoom(-ZOOM_STEP))
        c.bind("<Tab>", lambda e: (self.switch_doc(), "break")[1])
        c.bind("<a>", lambda e: self.add_crop())
        c.bind("<A>", lambda e: self.add_crop())
        c.bind("<u>", lambda e: self.undo_crop())
        c.bind("<U>", lambda e: self.undo_crop())
        c.bind("<v>", lambda e: self.paste_clipboard())
        c.bind("<V>", lambda e: self.paste_clipboard())
        c.bind("<p>", lambda e: self.is_proof_var.set(not self.is_proof_var.get()) or self._on_is_proof_toggle())
        c.bind("<P>", lambda e: self.is_proof_var.set(not self.is_proof_var.get()) or self._on_is_proof_toggle())
        c.bind("<Escape>", lambda e: self.clear_question())
        c.bind("<Return>", lambda e: self.finish_question())
        if len(self.paper.languages) > 1:
            c.bind("<l>", lambda e: self.toggle_language())
            c.bind("<L>", lambda e: self.toggle_language())
        c.bind("<g>", lambda e: self.prompt_jump_to_page())
        c.bind("<G>", lambda e: self.prompt_jump_to_page())
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _load_panel_from_state(self):
        s = self.state
        self.question_number_var.set(s.get("question_number", ""))
        self.answer_source = s.get("answer_source", "none")
        self._autofilling = True
        self.correct_answer_var.set(s.get("correct_answer", ""))
        self._autofilling = False
        self.question_type_var.set(s.get("question_type", QUESTION_TYPES[0]))
        self.answer_format_var.set(s.get("answer_format", ANSWER_FORMATS[0]))
        self.is_proof_var.set(bool(s.get("is_proof", False)))
        self.subject_var.set(s.get("subject", SUBJECTS[0]))
        self.topic_var.set(s.get("topic", ""))
        self.marks_var.set(str(s.get("marks", "")))
        self.negative_marks_var.set(str(s.get("negative_marks", "0")))
        self.language_var.set(s.get("language", self.paper.languages[0]))
        self.has_figure_var.set(bool(s.get("has_figure", False)))
        self.notes_text.delete("1.0", "end")
        self.notes_text.insert("1.0", s.get("notes", ""))
        self._update_answer_source_label()
        self._update_proof_state()

    def toggle_language(self):
        idx = list(self.paper.languages).index(self.language_var.get())
        self.language_var.set(self.paper.languages[(idx + 1) % len(self.paper.languages)])

    # ---- answer-source tracking ----

    def _on_question_number_change(self, *_args):
        if self.answer_source == "manual":
            return
        qnum = self.question_number_var.get().strip()
        ans = self.state.get("answer_key", {}).get(qnum)
        self._autofilling = True
        if ans is not None:
            self.correct_answer_var.set(ans)
            self.answer_source = "bulk_key"
        elif self.answer_source == "bulk_key":
            self.correct_answer_var.set("")
            self.answer_source = "none"
        self._autofilling = False
        self._update_answer_source_label()

    def _on_correct_answer_change(self, *_args):
        if self._autofilling:
            return
        self.answer_source = "manual"
        self._update_answer_source_label()

    def _update_answer_source_label(self):
        labels = {"bulk_key": "(auto-filled from pasted answer key)", "manual": "(manually entered)", "none": ""}
        self.answer_source_label_var.set(labels.get(self.answer_source, ""))

    def _on_is_proof_toggle(self):
        self._update_proof_state()

    def _update_proof_state(self):
        if self.is_proof_var.get():
            self.correct_answer_entry.configure(state="disabled")
        else:
            self.correct_answer_entry.configure(state="normal")

    # ---- rendering ----

    def render_page(self):
        dv = self.docs[self.active]
        self.canvas.delete("all")
        self.canvas.configure(highlightbackground=DOC_BORDER_COLOR[self.active])
        self.doc_label_var.set(DOC_LABEL[self.active] + (" (none)" if dv.renderer is None else ""))

        if dv.renderer is None:
            self.canvas.configure(scrollregion=(0, 0, 900, 300))
            self.canvas.create_text(
                450, 150,
                text="No solution PDF for this paper.\nUse 'Paste solution from clipboard' (V) instead.",
                fill="#666", font=("", 12), justify="center",
            )
            self.page_label_var.set("(no PDF)")
            self.zoom_label_var.set("--")
            self.pending_box_display = None
            self.pending_rect_id = None
            self.canvas.focus_set()
            return

        img = dv.renderer.render(dv.page_index)
        display_w = int(BASE_DISPLAY_WIDTH * dv.zoom)
        scale = display_w / img.width
        display_h = int(img.height * scale)
        resized = img.resize((display_w, display_h), Image.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(resized)
        dv.display_scale = scale

        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)
        self.canvas.configure(scrollregion=(0, 0, display_w, display_h))

        if self.active == "question":
            crops_here = [c for c in self.current_crops if c.page_index == dv.page_index]
        else:
            crops_here = [c for kind, c in self.solution_pieces if kind == "crop" and c.page_index == dv.page_index]
        for crop in crops_here:
            x0, y0, x1, y1 = [v * scale for v in crop.bbox_px]
            self.canvas.create_rectangle(x0, y0, x1, y1, outline="#2ecc71", width=2)

        self.pending_box_display = None
        self.pending_rect_id = None

        if dv.is_ranged:
            self.page_label_var.set(
                f"Page {dv.page_index + 1} / {dv.renderer.page_count}"
                f"   [{self.active} span: {dv.first_index + 1}-{dv.last_index + 1}]"
            )
        else:
            self.page_label_var.set(f"Page {dv.page_index + 1} / {dv.renderer.page_count}")
        self.zoom_label_var.set(f"{int(dv.zoom * 100)}%")
        self.canvas.focus_set()
        self.timer.note_page(dv.page_index + 1)

    def refresh_thumbnails(self):
        for child in self.q_thumb_frame.winfo_children():
            child.destroy()
        for child in self.s_thumb_frame.winfo_children():
            child.destroy()
        self.thumb_photo_refs.clear()

        if not self.current_crops:
            ttk.Label(self.q_thumb_frame, text="(none yet -- draw a box on the question PDF, then Add crop / A)").pack(
                side="left", padx=6, pady=4
            )
        else:
            for i, crop in enumerate(self.current_crops):
                piece = crop_piece(crop, self.docs["question"].renderer)
                piece = piece.copy()
                piece.thumbnail((90, 90))
                photo = ImageTk.PhotoImage(piece)
                self.thumb_photo_refs.append(photo)
                cell = ttk.Frame(self.q_thumb_frame)
                cell.pack(side="left", padx=4, pady=4)
                ttk.Label(cell, image=photo).pack()
                ttk.Label(cell, text=f"#{i + 1}  p{crop.page_index + 1}", font=("", 8)).pack()

        if not self.solution_pieces:
            ttk.Label(self.s_thumb_frame, text="(none yet -- draw a box on the solution PDF, or paste from clipboard)").pack(
                side="left", padx=6, pady=4
            )
        else:
            for i, (kind, obj) in enumerate(self.solution_pieces):
                if kind == "crop":
                    piece = crop_piece(obj, self.docs["solution"].renderer).copy()
                    tag = f"p{obj.page_index + 1}"
                else:
                    piece = obj.copy()
                    tag = "clip"
                piece.thumbnail((90, 90))
                photo = ImageTk.PhotoImage(piece)
                self.thumb_photo_refs.append(photo)
                cell = ttk.Frame(self.s_thumb_frame)
                cell.pack(side="left", padx=4, pady=4)
                ttk.Label(cell, image=photo).pack()
                ttk.Label(cell, text=f"#{i + 1}  {tag}", font=("", 8)).pack()

    # ---- navigation ----

    def prev_page(self):
        dv = self.docs[self.active]
        if dv.renderer is not None and dv.page_index > dv.first_index:
            dv.page_index -= 1
            self.render_page()
            self.refresh_thumbnails()
            self._log_page_view()

    def next_page(self):
        dv = self.docs[self.active]
        if dv.renderer is not None and dv.page_index < dv.last_index:
            dv.page_index += 1
            self.render_page()
            self.refresh_thumbnails()
            self._log_page_view()

    def prompt_jump_to_page(self):
        dv = self.docs[self.active]
        if dv.renderer is None:
            self._flash_status("No PDF loaded for this document.")
            return
        n = simpledialog.askinteger(
            "Go to page", f"Page number ({dv.first_index + 1}-{dv.last_index + 1}):",
            initialvalue=dv.page_index + 1,
            minvalue=dv.first_index + 1, maxvalue=dv.last_index + 1, parent=self.root,
        )
        if n is not None:
            dv.page_index = dv.clamp(n - 1)
            self.render_page()
            self.refresh_thumbnails()
            self._log_page_view()

    def _log_page_view(self):
        dv = self.docs[self.active]
        self.storage.log_event(self.session_id, "page_view", {"doc": self.active, "page": dv.page_index + 1})

    def adjust_zoom(self, delta):
        dv = self.docs[self.active]
        if dv.renderer is None:
            return
        dv.zoom = max(ZOOM_MIN, min(ZOOM_MAX, round(dv.zoom + delta, 2)))
        self.render_page()
        self.refresh_thumbnails()

    def switch_doc(self):
        old_dv = self.docs[self.active]
        if old_dv.renderer is not None:
            old_dv.scroll_x = self.canvas.xview()[0]
            old_dv.scroll_y = self.canvas.yview()[0]
        self.active = "solution" if self.active == "question" else "question"
        self.render_page()
        self.refresh_thumbnails()
        new_dv = self.docs[self.active]
        if new_dv.renderer is not None:
            self.canvas.xview_moveto(new_dv.scroll_x)
            self.canvas.yview_moveto(new_dv.scroll_y)
        self.storage.log_event(self.session_id, "doc_switch", {"active": self.active})

    # ---- rubber-band box ----

    def on_press(self, event):
        self.canvas.focus_set()
        if self.docs[self.active].renderer is None:
            return
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        self.drag_start = (x, y)
        if self.pending_rect_id is not None:
            self.canvas.delete(self.pending_rect_id)
        self.pending_rect_id = self.canvas.create_rectangle(x, y, x, y, outline="#e74c3c", width=2)

    def on_drag(self, event):
        if self.drag_start is None:
            return
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        x0, y0 = self.drag_start
        self.canvas.coords(self.pending_rect_id, x0, y0, x, y)

    def on_release(self, event):
        if self.drag_start is None:
            return
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        x0, y0 = self.drag_start
        self.drag_start = None
        x0, x1 = sorted((x0, x))
        y0, y1 = sorted((y0, y))
        if x1 - x0 < MIN_DRAG_PX or y1 - y0 < MIN_DRAG_PX:
            if self.pending_rect_id is not None:
                self.canvas.delete(self.pending_rect_id)
                self.pending_rect_id = None
            self.pending_box_display = None
            return
        self.pending_box_display = (x0, y0, x1, y1)
        self.timer.boxes_drawn += 1
        self.storage.log_event(self.session_id, "box_drawn", {"doc": self.active})

    # ---- crop management ----

    def add_crop(self):
        dv = self.docs[self.active]
        if dv.renderer is None:
            self._flash_status("No PDF on this document -- use Paste from clipboard (V) instead.")
            return
        if self.pending_box_display is None:
            self._flash_status("Draw a box first (click and drag on the page), then press Add crop.")
            return
        scale = dv.display_scale
        bbox_px = tuple(round(v / scale) for v in self.pending_box_display)
        bbox_pdf = px_to_pdf(bbox_px, dv.renderer.dpi)
        crop = Crop(doc=self.active, page_index=dv.page_index, bbox_px=bbox_px, bbox_pdf=bbox_pdf)

        if self.active == "question":
            self.current_crops.append(crop)
        else:
            self.solution_pieces.append(("crop", crop))

        if self.pending_rect_id is not None:
            self.canvas.itemconfig(self.pending_rect_id, outline="#2ecc71")
        self.pending_box_display = None
        self.pending_rect_id = None

        self.refresh_thumbnails()
        self._update_status()
        self.storage.log_event(self.session_id, "crop_added", {"doc": self.active, "page": dv.page_index + 1})

    def undo_crop(self):
        if self.active == "question":
            if not self.current_crops:
                return
            self.current_crops.pop()
        else:
            if not self.solution_pieces:
                return
            self.solution_pieces.pop()
        self.timer.crops_undone += 1
        self.render_page()
        self.refresh_thumbnails()
        self._update_status()
        self.storage.log_event(self.session_id, "crop_undone", {"doc": self.active})

    def paste_clipboard(self):
        try:
            img = ImageGrab.grabclipboard()
        except Exception as e:
            self._flash_status(f"Clipboard read failed: {e}")
            self.storage.log_event(self.session_id, "clipboard_paste_failed", {"error": str(e)})
            return
        if not isinstance(img, Image.Image):
            self._flash_status("Clipboard has no image -- copy a screen snip first (Win+Shift+S).")
            self.storage.log_event(self.session_id, "clipboard_paste_failed", {"reason": "no_image_on_clipboard"})
            return
        self.solution_pieces.append(("clip", img.convert("RGB")))
        self.refresh_thumbnails()
        self._update_status()
        self.storage.log_event(self.session_id, "clipboard_paste", {"size": list(img.size)})
        self._flash_status(f"Pasted a {img.width}x{img.height} clipboard image as a solution crop.")

    def clear_question(self):
        self.current_crops = []
        self.solution_pieces = []
        self.timer.clears += 1
        self.render_page()
        self.refresh_thumbnails()
        self._update_status()
        self.storage.log_event(self.session_id, "question_cleared", {})

    # ---- bulk answer key ----

    def prompt_answer_key(self):
        top = tk.Toplevel(self.root)
        top.title("Paste answer key")
        top.geometry("480x360")
        top.grab_set()
        ttk.Label(
            top, wraplength=460,
            text="Paste the answer key text below -- either explicit pairs "
                 "('1:C 2:A 3:D ...') or a plain positional sequence "
                 "('C A D B ...', one per question starting at Q1).",
        ).pack(anchor="w", padx=8, pady=(8, 4))
        text = tk.Text(top, height=14, wrap="word")
        text.pack(fill="both", expand=True, padx=8)
        try:
            text.insert("1.0", self.root.clipboard_get())
        except tk.TclError:
            pass
        status_var = tk.StringVar()
        ttk.Label(top, textvariable=status_var, foreground="#227744", wraplength=460).pack(
            anchor="w", padx=8, pady=4
        )
        parsed_holder = {}

        def do_preview():
            try:
                parsed = answer_keys.parse_answer_key(text.get("1.0", "end"))
            except ValueError as e:
                messagebox.showerror("Parse error", str(e), parent=top)
                return
            parsed_holder["parsed"] = parsed
            status_var.set(answer_keys.format_answer_key_preview(parsed))

        def do_save():
            do_preview()
            parsed = parsed_holder.get("parsed")
            if not parsed:
                return
            self.state["answer_key"] = parsed
            self.storage.save_state(self.state)
            self.storage.log_event(self.session_id, "answer_key_pasted", {"count": len(parsed)})
            self._on_question_number_change()
            top.destroy()

        btns = ttk.Frame(top)
        btns.pack(fill="x", padx=8, pady=8)
        ttk.Button(btns, text="Preview", command=do_preview).pack(side="left")
        ttk.Button(btns, text="Save", command=do_save).pack(side="right")
        ttk.Button(btns, text="Cancel", command=top.destroy).pack(side="right", padx=6)

    # ---- finish / save ----

    def _collect_panel_state(self) -> dict:
        return {
            "question_number": self.question_number_var.get().strip(),
            "question_type": self.question_type_var.get().strip(),
            "answer_format": self.answer_format_var.get().strip(),
            "is_proof": bool(self.is_proof_var.get()),
            "correct_answer": self.correct_answer_var.get().strip(),
            "answer_source": self.answer_source,
            "subject": self.subject_var.get().strip(),
            "topic": self.topic_var.get().strip(),
            "marks": self.marks_var.get().strip(),
            "negative_marks": self.negative_marks_var.get().strip(),
            "language": self.language_var.get(),
            "has_figure": bool(self.has_figure_var.get()),
            "notes": self.notes_text.get("1.0", "end").strip(),
        }

    def finish_question(self):
        if self.pending_box_display is not None:
            if messagebox.askyesno(
                "Uncommitted selection",
                "You have a drawn box that hasn't been added yet. Add it to this question before finishing?",
            ):
                self.add_crop()

        if not self.current_crops:
            messagebox.showwarning("No question crop", "Draw at least one box on the question PDF and press 'Add crop'.")
            return

        panel = self._collect_panel_state()
        if not panel["question_number"]:
            messagebox.showwarning("Missing Question Number", "Please fill in the Question Number field.")
            return
        if not panel["is_proof"] and not panel["correct_answer"]:
            messagebox.showwarning(
                "Missing Correct Answer",
                "Please fill in Correct Answer, or check 'Is proof / show that' if this question has no fixed answer.",
            )
            return
        if not self.solution_pieces:
            if not messagebox.askyesno("No solution captured", "No solution crop or clipboard paste yet. Continue without one?"):
                return

        try:
            question_image = stack_images([crop_piece(c, self.docs["question"].renderer) for c in self.current_crops])
        except ValueError as e:
            messagebox.showerror("Crop error", str(e))
            return

        solution_image = None
        solution_source = "none"
        if self.solution_pieces:
            kinds = {kind for kind, _ in self.solution_pieces}
            solution_source = "mixed" if len(kinds) > 1 else next(iter(kinds)).replace("crop", "pdf_crop").replace("clip", "clipboard")
            pieces = []
            for kind, obj in self.solution_pieces:
                pieces.append(crop_piece(obj, self.docs["solution"].renderer) if kind == "crop" else obj)
            try:
                solution_image = stack_images(pieces)
            except ValueError as e:
                messagebox.showerror("Crop error", str(e))
                return

        question_id, seq = self.storage.next_id(self.state)
        pages_1idx = sorted({c.page_index + 1 for c in self.current_crops})
        solution_pages_1idx = sorted({c.page_index + 1 for kind, c in self.solution_pieces if kind == "crop"})

        provenance = {
            "render_dpi": self.docs["question"].renderer.dpi,
            "tool_version": TOOL_VERSION,
            # None unless questions and solutions share one PDF; recorded so a
            # crop can be re-derived without consulting papers.py.
            "question_page_range": list(self.paper.question_page_range) if self.paper.question_page_range else None,
            "solution_page_range": list(self.paper.solution_page_range) if self.paper.solution_page_range else None,
            "shared_question_solution_pdf": self._shared_renderer,
            "interleaved_solutions": self.paper.interleaved_solutions,
            "question_pdf": pdf_provenance(self.paper.question_pdf, self.docs["question"].renderer.page_count),
            "solution_pdf": (
                pdf_provenance(self.paper.solution_pdf, self.docs["solution"].renderer.page_count)
                if self.docs["solution"].renderer is not None else None
            ),
        }
        telemetry = {
            "session_id": self.session_id,
            "started_at": self.timer.started_at_iso,
            "finished_at": now_iso(),
            "duration_s": self.timer.duration_s(),
            "boxes_drawn": self.timer.boxes_drawn,
            "crops_undone": self.timer.crops_undone,
            "clears": self.timer.clears,
            "pages_visited": self.timer.pages_visited,
            "zoom_at_save": self.docs["question"].zoom,
        }

        record = {
            "schema_version": "2.0.0",
            "id": question_id, "seq": seq,
            "split": self.paper.split,
            "exam": self.paper.exam, "paper": self.paper.key, "paper_title": self.paper.title,
            "year": self.paper.year, "paper_label": self.paper.paper_label,

            "question_number": panel["question_number"], "question_type": panel["question_type"],
            "answer_format": panel["answer_format"], "is_proof": panel["is_proof"],
            "correct_answer": "" if panel["is_proof"] else panel["correct_answer"],
            "answer_source": "none" if panel["is_proof"] else panel["answer_source"],
            "external_question_id": None,
            "subject": panel["subject"], "topic": panel["topic"],
            "marks": panel["marks"], "negative_marks": panel["negative_marks"],
            "has_figure": panel["has_figure"], "language": panel["language"], "notes": panel["notes"],

            "image_filename": f"{question_id}.png",
            # derived from the storage root, so eval keeps writing
            # "annotations/..." while train writes "annotations_training/..."
            "image_path": f"{self.storage.image_path_prefix()}/{question_id}.png",
            "image_size": [question_image.width, question_image.height],
            "pages": pages_1idx, "num_crops": len(self.current_crops),
            "crops": [
                {"doc": "question", "page": c.page_index + 1, "bbox_px": list(c.bbox_px), "bbox_pdf": list(c.bbox_pdf)}
                for c in self.current_crops
            ],

            "solution_image_filename": f"{question_id}_soln.png" if solution_image is not None else None,
            "solution_source": solution_source,
            "solution_source_url": self.paper.solution_source_url or None,
            "solution_pages": solution_pages_1idx,
            "solution_crops": [
                {"doc": "solution", "page": c.page_index + 1, "bbox_px": list(c.bbox_px), "bbox_pdf": list(c.bbox_pdf)}
                for kind, c in self.solution_pieces if kind == "crop"
            ],

            "provenance": provenance,
            "telemetry": telemetry,
            "annotator": ANNOTATOR_EMAIL,
            "created_at": now_iso(),
        }

        self.storage.append_record(question_image, solution_image, record)

        # Format/behavior fields persist to the next question. notes/is_proof/
        # has_figure always reset. question_number/correct_answer/answer_source
        # are persisted here too (so a quit-and-resume mid an English->Hindi
        # pair restores correctly) and only cleared below once a question is
        # actually complete (single-language papers, or the last language of
        # a bilingual pair) -- mirrors the original csir_net_annotator flow.
        _non_persisting = ("notes", "is_proof", "has_figure")
        self.state.update({k: v for k, v in panel.items() if k not in _non_persisting})
        self.state["notes"] = ""
        self.state["is_proof"] = False
        self.state["has_figure"] = False
        self.state["last_page_index"] = self.docs["question"].page_index
        if self.docs["solution"].renderer is not None:
            self.state["last_solution_page_index"] = self.docs["solution"].page_index

        bilingual = len(self.paper.languages) > 1
        just_saved_language = panel["language"]
        if bilingual:
            idx = list(self.paper.languages).index(just_saved_language)
            is_last_language = idx == len(self.paper.languages) - 1
            next_language = self.paper.languages[0] if is_last_language else self.paper.languages[idx + 1]
            self.language_var.set(next_language)
            self.state["language"] = next_language
            if is_last_language:
                self._reset_per_question_fields()
            # else: keep question_number/correct_answer/answer_source for the next language block
        else:
            self._reset_per_question_fields()

        self.notes_text.delete("1.0", "end")
        self.has_figure_var.set(False)
        self.is_proof_var.set(False)
        self._update_proof_state()
        self.storage.save_state(self.state)
        self.storage.log_event(self.session_id, "question_saved", {"id": question_id, "duration_s": telemetry["duration_s"]})

        self.current_crops = []
        self.solution_pieces = []
        self.timer.reset()
        self.render_page()
        self.refresh_thumbnails()
        self._update_status(last_saved=question_id)

    def _reset_per_question_fields(self):
        self.question_number_var.set("")
        self._autofilling = True
        self.correct_answer_var.set("")
        self._autofilling = False
        self.answer_source = "none"
        self.state["question_number"] = ""
        self.state["correct_answer"] = ""
        self.state["answer_source"] = "none"
        self._update_answer_source_label()

    # ---- misc ----

    def _update_status(self, last_saved=None):
        count = self.storage.count_records()
        msg = f"Saved in this paper: {count} question(s)."
        if last_saved:
            msg = f"Saved: {last_saved}\n" + msg
        self.status_var.set(msg)

    def _flash_status(self, msg):
        self.status_var.set(msg)

    def on_close(self):
        panel = self._collect_panel_state()
        self.state.update(panel)  # preserve exactly what's on screen, including any in-progress question
        self.state["last_page_index"] = self.docs["question"].page_index
        if self.docs["solution"].renderer is not None:
            self.state["last_solution_page_index"] = self.docs["solution"].page_index
        self.storage.save_state(self.state)
        self.storage.log_event(self.session_id, "session_end", {})
        self.docs["question"].renderer.close()
        if self.docs["solution"].renderer is not None and not self._shared_renderer:
            self.docs["solution"].renderer.close()
        self.root.destroy()


def prompt_paper_choice(root: tk.Tk, split=None):
    top = tk.Toplevel(root)
    top.title("Choose a paper" + (f" ({split})" if split else ""))
    top.geometry("860x420")
    top.grab_set()

    heading = "Choose a question paper to annotate:"
    if split:
        heading = f"Choose a {split} question paper to annotate:"
    ttk.Label(top, text=heading).pack(anchor="w", padx=10, pady=(10, 4))
    keys = sorted(PAPERS.keys(), key=lambda k: (PAPERS[k].split, PAPERS[k].exam, PAPERS[k].year, k))
    if split:
        keys = [k for k in keys if PAPERS[k].split == split]
    listbox = tk.Listbox(top, height=min(24, len(keys)), font=("Consolas", 9))
    for key in keys:
        p = PAPERS[key]
        listbox.insert("end", f"{p.split:5s} {p.exam:24s} {key:28s} {p.title}")
    listbox.selection_set(0)
    listbox.pack(fill="both", expand=True, padx=10, pady=4)

    chosen = {"key": None}

    def confirm():
        sel = listbox.curselection()
        if sel:
            chosen["key"] = keys[sel[0]]
        top.destroy()

    ttk.Button(top, text="Open", command=confirm).pack(pady=8)
    top.protocol("WM_DELETE_WINDOW", confirm)
    root.wait_window(top)
    return chosen["key"]


def main():
    parser = argparse.ArgumentParser(description="Multi-exam question-paper annotation tool")
    parser.add_argument("--paper", choices=list(PAPERS.keys()), default=None, help="Paper key to annotate")
    parser.add_argument("--page", type=int, default=None, help="1-indexed question-PDF page to start on (default: resume)")
    parser.add_argument(
        "--split", choices=list(SPLITS), default=None,
        help="Restrict the picker to one split. A paper's own split always "
             "decides where its records are written; this only filters the "
             "picker and guards --paper against a split you did not intend.",
    )
    args = parser.parse_args()

    root = tk.Tk()
    root.withdraw()

    paper_key = args.paper
    if paper_key is not None and args.split and PAPERS[paper_key].split != args.split:
        # Refuse rather than silently honouring the registry: being wrong about
        # which split you are annotating is exactly the mistake that
        # contaminates a train/eval boundary.
        parser.error(
            f"--paper {paper_key} is a {PAPERS[paper_key].split!r} paper but --split {args.split!r} was given. "
            f"Drop --split, or pick a {args.split} paper."
        )
    if paper_key is None:
        paper_key = prompt_paper_choice(root, args.split)
        if paper_key is None:
            sys.exit(0)

    root.deiconify()
    AnnotatorApp(root, paper_key, start_page_1idx=args.page)
    root.mainloop()


if __name__ == "__main__":
    main()
