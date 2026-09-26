"""CSIR-NET Mathematical Sciences — exam-paper annotation tool.

Load an official CSIR-NET question paper PDF page by page, draw one or more
bounding boxes around a single question (English or Hindi block; a box per
page if a question spans a page break), fill in the exam-software metadata
fields shown alongside each question, and save the stacked crop as a PNG
plus a structured metadata record.

Usage:
    python app.py --paper csir_net_2024 --page 5
    python app.py                          # prompts for a paper, resumes last page

Shortcuts (active while the page canvas has keyboard focus):
    Left/Right   previous/next page
    +/-          zoom in/out
    A            add the currently drawn box to this question
    U            undo the last added crop
    Escape       clear all crops for the current question
    Enter        finish & save the current question
    L            toggle English/Hindi
    G            jump to a specific page
"""

import argparse
import sys
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from PIL import Image, ImageTk

from assemble import Crop, stack_crops
from papers import PAPERS, get_paper
from pdf_render import PageRenderer
from storage import PaperStorage, now_iso

QUESTION_TYPES = ["MCQ", "MSQ", "Numerical", "Subjective", "Matching"]
OPTION_ORIENTATIONS = ["Vertical", "Horizontal"]
LANGUAGES = ["English", "Hindi"]

BASE_DISPLAY_WIDTH = 900
ZOOM_STEP = 0.15
ZOOM_MIN = 0.4
ZOOM_MAX = 3.0
MIN_DRAG_PX = 4  # smaller drags are treated as accidental clicks, not boxes

# (state_key, label, default) for the boolean exam-software fields, shown as checkbuttons
BOOL_FIELDS = [
    ("option_shuffling", "Option Shuffling"),
    ("display_question_number", "Display Question Number"),
    ("is_question_mandatory", "Is Question Mandatory"),
    ("calculator", "Calculator"),
    ("single_line_question_option", "Single Line Question Option"),
    ("allowed_progression", "Allowed Progression"),
    ("play_on_load", "Play On Load"),
    ("control_enable", "Control Enable"),
    ("allow_volume_control", "Allow Volume Control"),
]

# (state_key, label) for free-text/numeric fields, shown as label+entry rows
TEXT_FIELDS = [
    ("response_time", "Response Time"),
    ("think_time", "Think Time"),
    ("minimum_instruction_time", "Minimum Instruction Time"),
    ("number_of_replay", "Number of Replay"),
    ("replay_interval_seconds", "Time interval to replay (s)"),
    ("correct_marks", "Correct Marks"),
    ("wrong_marks", "Wrong Marks"),
]


class AnnotatorApp:
    def __init__(self, root: tk.Tk, paper_key: str, start_page_1idx: int | None = None):
        self.root = root
        self.paper = get_paper(paper_key)
        self.storage = PaperStorage(paper_key)
        self.renderer = PageRenderer(self.paper.pdf_path)
        self.state = self.storage.load_state()

        if start_page_1idx is not None:
            self.page_index = max(0, min(start_page_1idx - 1, self.renderer.page_count - 1))
        else:
            self.page_index = max(0, min(self.state.get("last_page_index", 0), self.renderer.page_count - 1))

        self.zoom = 1.0
        self.display_scale = 1.0
        self.current_crops: list[Crop] = []
        self.pending_box_display: tuple[float, float, float, float] | None = None
        self.pending_rect_id: int | None = None
        self.drag_start: tuple[float, float] | None = None
        self.thumb_photo_refs: list[ImageTk.PhotoImage] = []

        self.bool_vars: dict[str, tk.BooleanVar] = {}
        self.text_vars: dict[str, tk.StringVar] = {}

        self._build_ui()
        self._bind_shortcuts()
        self._load_panel_from_state()
        self.render_page()
        self.refresh_thumbnails()
        self.canvas.focus_set()

    # ---- UI construction ----

    def _build_ui(self):
        self.root.title(f"CSIR-NET Annotator — {self.paper.title}")
        self.root.geometry("1500x980")

        main = ttk.Frame(self.root)
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main)
        left.pack(side="left", fill="both", expand=True)

        nav = ttk.Frame(left)
        nav.pack(side="top", fill="x")
        ttk.Button(nav, text="< Prev", command=self.prev_page).pack(side="left", padx=2, pady=2)
        ttk.Button(nav, text="Next >", command=self.next_page).pack(side="left", padx=2, pady=2)
        self.page_label_var = tk.StringVar()
        ttk.Label(nav, textvariable=self.page_label_var).pack(side="left", padx=10)
        ttk.Button(nav, text="Go to page... (G)", command=self.prompt_jump_to_page).pack(side="left", padx=2)
        ttk.Button(nav, text="Zoom -", command=lambda: self.adjust_zoom(-ZOOM_STEP)).pack(side="left", padx=(20, 2))
        ttk.Button(nav, text="Zoom +", command=lambda: self.adjust_zoom(ZOOM_STEP)).pack(side="left", padx=2)
        self.zoom_label_var = tk.StringVar()
        ttk.Label(nav, textvariable=self.zoom_label_var).pack(side="left", padx=6)

        canvas_frame = ttk.Frame(left)
        canvas_frame.pack(side="top", fill="both", expand=True)
        self.canvas = tk.Canvas(canvas_frame, bg="gray80", highlightthickness=0, takefocus=1)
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

        self.thumb_frame = ttk.LabelFrame(left, text="Crops in current question")
        self.thumb_frame.pack(side="bottom", fill="x", pady=4)

        self._build_panel(main)

    def _build_panel(self, main):
        panel_outer = ttk.Frame(main, width=380)
        panel_outer.pack(side="right", fill="y")
        panel_outer.pack_propagate(False)

        ttk.Label(panel_outer, text=self.paper.title, wraplength=360, font=("", 10, "bold")).pack(
            anchor="w", padx=8, pady=(8, 4)
        )

        # Scrollable body, since there are ~20 metadata fields.
        panel_canvas = tk.Canvas(panel_outer, highlightthickness=0)
        vscroll = ttk.Scrollbar(panel_outer, orient="vertical", command=panel_canvas.yview)
        panel_canvas.configure(yscrollcommand=vscroll.set)
        panel_canvas.pack(side="left", fill="both", expand=True)
        vscroll.pack(side="right", fill="y")

        panel = ttk.Frame(panel_canvas)
        panel_window = panel_canvas.create_window((0, 0), window=panel, anchor="nw")

        def _on_panel_configure(_event):
            panel_canvas.configure(scrollregion=panel_canvas.bbox("all"))

        def _on_canvas_configure(event):
            panel_canvas.itemconfig(panel_window, width=event.width)

        panel.bind("<Configure>", _on_panel_configure)
        panel_canvas.bind("<Configure>", _on_canvas_configure)

        def _on_mousewheel(event):
            panel_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        panel_canvas.bind_all("<MouseWheel>", _on_mousewheel)

        def labeled_entry(parent, label, var):
            ttk.Label(parent, text=label).pack(anchor="w", padx=8, pady=(6, 0))
            entry = ttk.Entry(parent, textvariable=var)
            entry.pack(fill="x", padx=8)
            return entry

        # ---- per-question identity ----
        ttk.Label(panel, text="Per-question", font=("", 9, "bold")).pack(anchor="w", padx=8, pady=(8, 0))

        self.question_number_var = tk.StringVar()
        labeled_entry(panel, "Question Number", self.question_number_var)

        self.question_id_var = tk.StringVar()
        labeled_entry(panel, "Question Id", self.question_id_var)

        ttk.Label(panel, text="Language").pack(anchor="w", padx=8, pady=(6, 0))
        self.language_var = tk.StringVar(value=LANGUAGES[0])
        lang_frame = ttk.Frame(panel)
        lang_frame.pack(fill="x", padx=8)
        for lang in LANGUAGES:
            ttk.Radiobutton(lang_frame, text=lang, value=lang, variable=self.language_var).pack(side="left")

        self.correct_answer_var = tk.StringVar()
        labeled_entry(panel, "Correct Answer (from answer key)", self.correct_answer_var)

        ttk.Separator(panel).pack(fill="x", padx=8, pady=10)

        # ---- exam-software format fields (persist across questions) ----
        ttk.Label(panel, text="Format settings (persist across questions)", font=("", 9, "bold")).pack(
            anchor="w", padx=8
        )

        ttk.Label(panel, text="Question Type").pack(anchor="w", padx=8, pady=(6, 0))
        self.question_type_var = tk.StringVar(value=QUESTION_TYPES[0])
        ttk.Combobox(panel, textvariable=self.question_type_var, values=QUESTION_TYPES).pack(fill="x", padx=8)

        ttk.Label(panel, text="Option Orientation").pack(anchor="w", padx=8, pady=(6, 0))
        self.option_orientation_var = tk.StringVar(value=OPTION_ORIENTATIONS[0])
        ttk.Combobox(
            panel, textvariable=self.option_orientation_var, values=OPTION_ORIENTATIONS, state="readonly"
        ).pack(fill="x", padx=8)

        bool_frame = ttk.Frame(panel)
        bool_frame.pack(fill="x", padx=8, pady=(8, 0))
        for i, (key, label) in enumerate(BOOL_FIELDS):
            var = tk.BooleanVar(value=False)
            self.bool_vars[key] = var
            ttk.Checkbutton(bool_frame, text=label, variable=var).grid(
                row=i // 2, column=i % 2, sticky="w", padx=(0, 6), pady=2
            )

        for key, label in TEXT_FIELDS:
            var = tk.StringVar()
            self.text_vars[key] = var
            labeled_entry(panel, label, var)

        ttk.Label(panel, text="Notes").pack(anchor="w", padx=8, pady=(6, 0))
        self.notes_text = tk.Text(panel, height=4, wrap="word")
        self.notes_text.pack(fill="x", padx=8)

        ttk.Separator(panel).pack(fill="x", padx=8, pady=10)

        btns = ttk.Frame(panel)
        btns.pack(fill="x", padx=8)
        ttk.Button(btns, text="Add crop (A)", command=self.add_crop).pack(fill="x", pady=2)
        ttk.Button(btns, text="Undo last crop (U)", command=self.undo_crop).pack(fill="x", pady=2)
        ttk.Button(btns, text="Clear question (Esc)", command=self.clear_question).pack(fill="x", pady=2)
        ttk.Button(btns, text="Toggle language (L)", command=self.toggle_language).pack(fill="x", pady=2)
        ttk.Button(btns, text="Finish question (Enter)", command=self.finish_question).pack(fill="x", pady=(10, 2))

        ttk.Separator(panel).pack(fill="x", padx=8, pady=10)
        self.status_var = tk.StringVar()
        ttk.Label(panel, textvariable=self.status_var, wraplength=360, foreground="#227744").pack(
            anchor="w", padx=8, pady=(0, 12)
        )
        self._update_status()

    def _bind_shortcuts(self):
        c = self.canvas
        c.bind("<Left>", lambda e: self.prev_page())
        c.bind("<Right>", lambda e: self.next_page())
        c.bind("<plus>", lambda e: self.adjust_zoom(ZOOM_STEP))
        c.bind("<equal>", lambda e: self.adjust_zoom(ZOOM_STEP))
        c.bind("<KP_Add>", lambda e: self.adjust_zoom(ZOOM_STEP))
        c.bind("<minus>", lambda e: self.adjust_zoom(-ZOOM_STEP))
        c.bind("<KP_Subtract>", lambda e: self.adjust_zoom(-ZOOM_STEP))
        c.bind("<a>", lambda e: self.add_crop())
        c.bind("<A>", lambda e: self.add_crop())
        c.bind("<u>", lambda e: self.undo_crop())
        c.bind("<U>", lambda e: self.undo_crop())
        c.bind("<Escape>", lambda e: self.clear_question())
        c.bind("<Return>", lambda e: self.finish_question())
        c.bind("<l>", lambda e: self.toggle_language())
        c.bind("<L>", lambda e: self.toggle_language())
        c.bind("<g>", lambda e: self.prompt_jump_to_page())
        c.bind("<G>", lambda e: self.prompt_jump_to_page())
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _load_panel_from_state(self):
        s = self.state
        self.question_number_var.set(s.get("question_number", ""))
        self.question_id_var.set(s.get("question_id", ""))
        self.language_var.set(s.get("language", LANGUAGES[0]))
        self.correct_answer_var.set(s.get("correct_answer", ""))
        self.question_type_var.set(s.get("question_type", QUESTION_TYPES[0]))
        self.option_orientation_var.set(s.get("option_orientation", OPTION_ORIENTATIONS[0]))
        for key, _label in BOOL_FIELDS:
            self.bool_vars[key].set(bool(s.get(key, False)))
        for key, _label in TEXT_FIELDS:
            self.text_vars[key].set(str(s.get(key, "")))
        self.notes_text.delete("1.0", "end")
        self.notes_text.insert("1.0", s.get("notes", ""))

    def toggle_language(self):
        current = self.language_var.get()
        self.language_var.set("Hindi" if current == "English" else "English")

    # ---- rendering ----

    def render_page(self):
        img = self.renderer.render(self.page_index)
        display_w = int(BASE_DISPLAY_WIDTH * self.zoom)
        scale = display_w / img.width
        display_h = int(img.height * scale)
        resized = img.resize((display_w, display_h), Image.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(resized)
        self.display_scale = scale

        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)
        self.canvas.configure(scrollregion=(0, 0, display_w, display_h))

        for crop in self.current_crops:
            if crop.page_index == self.page_index:
                x0, y0, x1, y1 = [v * scale for v in crop.bbox_px]
                self.canvas.create_rectangle(x0, y0, x1, y1, outline="#2ecc71", width=2)

        self.pending_box_display = None
        self.pending_rect_id = None

        self.page_label_var.set(f"Page {self.page_index + 1} / {self.renderer.page_count}")
        self.zoom_label_var.set(f"{int(self.zoom * 100)}%")
        self.canvas.focus_set()

    def refresh_thumbnails(self):
        for child in self.thumb_frame.winfo_children():
            child.destroy()
        self.thumb_photo_refs.clear()
        if not self.current_crops:
            ttk.Label(self.thumb_frame, text="(none yet — draw a box, then press Add crop / A)").pack(
                side="left", padx=6, pady=4
            )
            return
        for i, crop in enumerate(self.current_crops):
            page_img = self.renderer.render(crop.page_index)
            piece = page_img.crop(crop.bbox_px)
            piece.thumbnail((90, 90))
            photo = ImageTk.PhotoImage(piece)
            self.thumb_photo_refs.append(photo)
            cell = ttk.Frame(self.thumb_frame)
            cell.pack(side="left", padx=4, pady=4)
            ttk.Label(cell, image=photo).pack()
            ttk.Label(cell, text=f"#{i + 1}  p{crop.page_index + 1}", font=("", 8)).pack()

    # ---- navigation ----

    def prev_page(self):
        if self.page_index > 0:
            self.page_index -= 1
            self.render_page()
            self.refresh_thumbnails()

    def next_page(self):
        if self.page_index < self.renderer.page_count - 1:
            self.page_index += 1
            self.render_page()
            self.refresh_thumbnails()

    def prompt_jump_to_page(self):
        n = simpledialog.askinteger(
            "Go to page",
            f"Page number (1-{self.renderer.page_count}):",
            initialvalue=self.page_index + 1,
            minvalue=1,
            maxvalue=self.renderer.page_count,
            parent=self.root,
        )
        if n is not None:
            self.page_index = n - 1
            self.render_page()
            self.refresh_thumbnails()

    def adjust_zoom(self, delta):
        self.zoom = max(ZOOM_MIN, min(ZOOM_MAX, round(self.zoom + delta, 2)))
        self.render_page()
        self.refresh_thumbnails()

    # ---- rubber-band box ----

    def on_press(self, event):
        self.canvas.focus_set()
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

    # ---- crop management ----

    def add_crop(self):
        if self.pending_box_display is None:
            self._flash_status("Draw a box first (click and drag on the page), then press Add crop.")
            return
        scale = self.display_scale
        x0, y0, x1, y1 = (round(v / scale) for v in self.pending_box_display)
        crop = Crop(page_index=self.page_index, bbox_px=(x0, y0, x1, y1))
        self.current_crops.append(crop)

        if self.pending_rect_id is not None:
            self.canvas.itemconfig(self.pending_rect_id, outline="#2ecc71")
        self.pending_box_display = None
        self.pending_rect_id = None

        self.refresh_thumbnails()
        self._update_status()

    def undo_crop(self):
        if not self.current_crops:
            return
        self.current_crops.pop()
        self.render_page()
        self.refresh_thumbnails()
        self._update_status()

    def clear_question(self):
        self.current_crops = []
        self.render_page()
        self.refresh_thumbnails()
        self._update_status()

    # ---- finish / save ----

    def _collect_panel_state(self) -> dict:
        data = {
            "question_number": self.question_number_var.get().strip(),
            "question_id": self.question_id_var.get().strip(),
            "language": self.language_var.get(),
            "correct_answer": self.correct_answer_var.get().strip(),
            "question_type": self.question_type_var.get().strip(),
            "option_orientation": self.option_orientation_var.get().strip(),
            "notes": self.notes_text.get("1.0", "end").strip(),
        }
        for key, _label in BOOL_FIELDS:
            data[key] = bool(self.bool_vars[key].get())
        for key, _label in TEXT_FIELDS:
            data[key] = self.text_vars[key].get().strip()
        return data

    def finish_question(self):
        if self.pending_box_display is not None:
            if messagebox.askyesno(
                "Uncommitted selection",
                "You have a drawn box that hasn't been added yet. Add it to this question before finishing?",
            ):
                self.add_crop()

        if not self.current_crops:
            messagebox.showwarning("No crops", "Draw at least one box and press 'Add crop' before finishing.")
            return

        panel = self._collect_panel_state()
        if not panel["question_number"]:
            messagebox.showwarning("Missing Question Number", "Please fill in the Question Number field.")
            return
        if not panel["question_id"]:
            messagebox.showwarning("Missing Question Id", "Please fill in the Question Id field.")
            return

        try:
            image = stack_crops(self.current_crops, self.renderer)
        except ValueError as e:
            messagebox.showerror("Crop error", str(e))
            return

        question_id_str, seq = self.storage.next_id(self.state, panel["language"])
        pages_1idx = sorted({c.page_index + 1 for c in self.current_crops})

        record = {
            "schema_version": "1.0.0",
            "id": question_id_str,
            "seq": seq,
            "image_filename": f"{question_id_str}.png",
            "image_path": f"annotations/{self.paper.key}/images/{question_id_str}.png",
            "paper": self.paper.key,
            "paper_title": self.paper.title,
            "source_pdf": self.paper.pdf_path.name,
            "year": self.paper.year,
            "question_number": panel["question_number"],
            "question_id": panel["question_id"],
            "language": panel["language"],
            "correct_answer": panel["correct_answer"],
            "question_type": panel["question_type"],
            "option_shuffling": panel["option_shuffling"],
            "display_question_number": panel["display_question_number"],
            "is_question_mandatory": panel["is_question_mandatory"],
            "calculator": panel["calculator"],
            "response_time": panel["response_time"],
            "think_time": panel["think_time"],
            "minimum_instruction_time": panel["minimum_instruction_time"],
            "single_line_question_option": panel["single_line_question_option"],
            "option_orientation": panel["option_orientation"],
            "allowed_progression": panel["allowed_progression"],
            "number_of_replay": panel["number_of_replay"],
            "play_on_load": panel["play_on_load"],
            "control_enable": panel["control_enable"],
            "replay_interval_seconds": panel["replay_interval_seconds"],
            "allow_volume_control": panel["allow_volume_control"],
            "correct_marks": panel["correct_marks"],
            "wrong_marks": panel["wrong_marks"],
            "notes": panel["notes"],
            "pages": pages_1idx,
            "num_crops": len(self.current_crops),
            "crops": [{"page": c.page_index + 1, "bbox_px": list(c.bbox_px)} for c in self.current_crops],
            "render_dpi": self.renderer.dpi,
            "image_size": [image.width, image.height],
            "annotator": "writer.arka@gmail.com",
            "created_at": now_iso(),
        }

        self.storage.append_record(image, record)

        # Format/behavior fields persist to the next question. English/Hindi
        # blocks for the same question share question_number/id/answer, so
        # only clear those once the pair is complete (Hindi -> back to
        # English signals "start of a new question").
        just_saved_language = panel["language"]
        self.state.update({k: v for k, v in panel.items() if k not in ("notes",)})
        self.state["notes"] = ""
        self.state["last_page_index"] = self.page_index

        if just_saved_language == "English":
            self.language_var.set("Hindi")
            self.state["language"] = "Hindi"
        else:
            self.language_var.set("English")
            self.state["language"] = "English"
            self.question_number_var.set("")
            self.question_id_var.set("")
            self.correct_answer_var.set("")
            self.state["question_number"] = ""
            self.state["question_id"] = ""
            self.state["correct_answer"] = ""

        self.notes_text.delete("1.0", "end")
        self.storage.save_state(self.state)

        self.current_crops = []
        self.render_page()
        self.refresh_thumbnails()
        self._update_status(last_saved=question_id_str)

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
        self.state.update(panel)
        self.state["last_page_index"] = self.page_index
        self.storage.save_state(self.state)
        self.renderer.close()
        self.root.destroy()


def prompt_paper_choice(root: tk.Tk) -> str | None:
    """Show a small modal listbox to pick a paper key when --paper wasn't given."""
    top = tk.Toplevel(root)
    top.title("Choose a paper")
    top.geometry("460x180")
    top.grab_set()

    ttk.Label(top, text="Choose a question paper to annotate:").pack(anchor="w", padx=10, pady=(10, 4))
    keys = list(PAPERS.keys())
    listbox = tk.Listbox(top, height=len(keys))
    for key in keys:
        listbox.insert("end", f"{key}  —  {PAPERS[key].title}")
    listbox.selection_set(0)
    listbox.pack(fill="both", expand=True, padx=10, pady=4)

    chosen: dict[str, str | None] = {"key": None}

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
    parser = argparse.ArgumentParser(description="CSIR-NET Mathematical Sciences annotation tool")
    parser.add_argument("--paper", choices=list(PAPERS.keys()), default=None, help="Paper key to annotate")
    parser.add_argument("--page", type=int, default=None, help="1-indexed PDF page to start on (default: resume)")
    args = parser.parse_args()

    root = tk.Tk()
    root.withdraw()

    paper_key = args.paper
    if paper_key is None:
        paper_key = prompt_paper_choice(root)
        if paper_key is None:
            sys.exit(0)

    root.deiconify()
    AnnotatorApp(root, paper_key, start_page_1idx=args.page)
    root.mainloop()


if __name__ == "__main__":
    main()
