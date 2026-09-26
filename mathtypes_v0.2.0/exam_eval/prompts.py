"""The single-turn prompt sent alongside each question image. Its source is
hashed into config.fingerprint_for(), so editing this file marks every
existing result cell stale (re-run with --refresh).

Generalizes csir_net_eval/prompts.py (which only ever had to phrase one
exam's MCQ/MSQ) across five exams and four answer_format values
(SingleLetter, MultiLetter, Number, Expression). Deliberately does NOT
infer letter-vs-number phrasing from the correct_answer's own value (which
would mean peeking at the answer to decide how to phrase the question) --
instead the instruction just says "answer exactly as the choices are
labeled in the image", which is correct regardless of whether that paper
labels options A/B/C (TMUA, STEP) or 1/2/3 (CSIR-NET).
"""

# Appended to both multiple-choice rules. Some papers legitimately have a
# question where no listed option is correct (an annulled or errata'd
# question -- IME gabaritos mark these "ANULADA", and one ITA key in the
# corpus is already "N/A"). Without this, a model has no way to say so and
# is forced into a wrong guess. scoring.py treats "N/A" as its own answer,
# NOT as option A -- see _NO_CORRECT_OPTION_RE there.
_NONE_CORRECT_CLAUSE = (
    'If none of the listed choices is correct, answer exactly "Final Answer: N/A".'
)

_LANGUAGE_NOTE = {
    "English": "",
    "Hindi": " The question is written in Hindi.",
    "Portuguese": " The question is written in Portuguese (this is a Brazilian university entrance exam).",
}


def _kind_and_answer_rule(question_type: str, answer_format: str) -> "tuple[str, str]":
    qtype = (question_type or "").strip().upper()
    fmt = (answer_format or "").strip()

    if fmt == "MultiLetter" or qtype == "MSQ":
        kind_line = "This question may have ONE OR MORE correct choices among those shown."
        answer_rule = (
            'Give every choice you believe is correct, comma-separated, in the exact form the choices are '
            'labeled in the image (e.g. "Final Answer: A,C" or "Final Answer: 1,3,4"). No partial credit is '
            "given for an incomplete or over-inclusive set, so include all and only the choices you're "
            "confident in. " + _NONE_CORRECT_CLAUSE
        )
    elif fmt == "SingleLetter" or qtype == "MCQ":
        kind_line = "Exactly ONE of the choices shown is correct."
        answer_rule = (
            'Give exactly one choice, in the exact form it is labeled in the image (e.g. "Final Answer: C" '
            'or "Final Answer: 2"). ' + _NONE_CORRECT_CLAUSE
        )
    elif fmt == "Number" or qtype == "Numerical":
        kind_line = "This question expects a single numeric answer (no multiple-choice options)."
        answer_rule = (
            'Give a single numeric value -- a decimal or a simplified fraction, e.g. "Final Answer: 3.5" or '
            '"Final Answer: 7/2". Do not include units or extra text on that line.'
        )
    elif fmt == "Expression":
        kind_line = "This question expects a closed-form mathematical expression as the answer."
        answer_rule = (
            'Give the exact final expression in plain math or LaTeX notation, e.g. "Final Answer: x^2 + 1" '
            'or "Final Answer: \\frac{\\pi}{4}".'
        )
    else:
        kind_line = "Answer the question shown in the image."
        answer_rule = 'State your final answer concisely on the last line, e.g. "Final Answer: ...".'

    return kind_line, answer_rule


def build_question_prompt(paper_title: str, question_type: str, answer_format: str, language: str) -> str:
    kind_line, answer_rule = _kind_and_answer_rule(question_type, answer_format)
    language_note = _LANGUAGE_NOTE.get(language, "")
    has_choices = (answer_format or "").strip() in ("SingleLetter", "MultiLetter")
    image_note = ", including its answer choices" if has_choices else ""
    return (
        f"You are taking the {paper_title} exam. The question is shown in the attached image"
        f"{image_note}.{language_note}\n\n"
        f"{kind_line}\n\n"
        "Work through the problem rigorously, showing your reasoning. Then, on the very last line "
        "of your response, output your final answer in exactly this format, with nothing after it:\n\n"
        "Final Answer: <your answer>\n\n"
        f"{answer_rule}"
    )
