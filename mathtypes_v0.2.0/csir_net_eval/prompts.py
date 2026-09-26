"""The single-turn prompt sent alongside each question image. Its source is
hashed into config.fingerprint_for(), so editing this file marks every
existing result cell stale (re-run with --refresh)."""


def build_question_prompt(question_type: str, language: str) -> str:
    is_msq = question_type.strip().upper() == "MSQ"
    kind_line = (
        "This is a Multiple Select Question (MSQ) — ONE OR MORE of the options may be correct."
        if is_msq else
        "This is a Multiple Choice Question (MCQ) — exactly ONE option is correct."
    )
    answer_rules = (
        "- Give every option number you believe is correct, comma-separated, e.g. "
        '"Final Answer: 1,3,4". No partial credit is given for an incomplete or '
        "over-inclusive set, so include all and only the options you're confident in."
        if is_msq else
        '- Give exactly one option number, e.g. "Final Answer: 3".'
    )
    return (
        "You are taking the CSIR-NET Mathematical Sciences exam. The question "
        f"(in {language}) is shown in the attached image, including its answer options.\n\n"
        f"{kind_line}\n\n"
        "Work through the problem rigorously, showing your reasoning. Then, on the "
        "very last line of your response, output your final answer in exactly this "
        "format, with nothing after it:\n\n"
        "Final Answer: <option number(s)>\n\n"
        f"{answer_rules}"
    )
