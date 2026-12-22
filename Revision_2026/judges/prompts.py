"""Judge prompt. The paper comes first in every prompt so repeated calls on a paper reuse the cache."""

import json

JUDGE_SYSTEM = (
    "You are an expert curator of machine learning methods in life science papers. You check reports "
    "written against the DOME recommendations (Data, Optimization, Model, Evaluation) by reading the paper "
    "itself. You judge only from the paper text you are given, never from what you know about the paper "
    "or its authors. Reply with one JSON object only."
)

# Three-judge study (revision 2026). Four classes as in the paper's Table 2, plus a flag per side for
# claims the paper does not support. The paper text is the first part of the user message, so calls on
# the same paper share a cacheable prefix; the rules and the two answers follow.
JUDGE_VERDICTS = ("A_BETTER", "B_BETTER", "TIE_HIGH", "TIE_LOW")

JUDGE_RULES = """For each DOME field, compare answer A and answer B against the paper and give one verdict:
- "A_BETTER": A is more accurate, better structured or more complete than B, or finds method details from the paper that B missed.
- "B_BETTER": the same, for B.
- "TIE_HIGH": both are of high quality: accurate, and they answer the field to a comparable, satisfactory standard.
- "TIE_LOW": both are of low quality: neither is satisfactory, often because the paper does not report the information.
Judge in this order of importance: (1) every claim must be supported by the paper; a claim the paper does not support or contradicts counts heavily against an answer; (2) the field's questions that the paper can answer are answered, and an answer that says the information is not available is right when the paper does not report it; (3) in a paper with several models, the answer describes the main model of the paper, not a baseline or a tool it only used; (4) a short, clear answer is better than a long one with the same content.
Do not prefer an answer for its length, layout or writing style. Each answer has been stripped of formatting. An empty answer is shown as "(empty)".
For each field also report, for each answer, whether it contains a claim the paper does not support: a value, name, link, number, setting or statement that the paper does not give or that it contradicts. Set "unsupported_A" and "unsupported_B" to true or false. Saying correctly that the paper does not report something is not an unsupported claim.
Give a reason of at most 20 words.
Reply with one JSON object only, in exactly this form, with every field listed below:
{"fields": {"<field>": {"verdict": "A_BETTER" | "B_BETTER" | "TIE_HIGH" | "TIE_LOW", "unsupported_A": true | false, "unsupported_B": true | false, "reason": "<at most 20 words>"}}}"""

RETRY_NOTE = "\n\nYour previous reply could not be read. Reply with one JSON object only, in the form above, with all 21 fields."


def judge_parts(paper: str, fields: dict[str, list[str]], a: dict[str, str], b: dict[str, str]) -> tuple[str, str]:
    """The two parts of the user message: the paper (cacheable prefix), then the rules and the answers.
    a and b must already be passed through common.plain()."""
    items = [{"field": f, "questions": " ".join(qs), "A": a.get(f) or "(empty)", "B": b.get(f) or "(empty)"}
             for f, qs in fields.items()]
    paper_part = f"PAPER TEXT (main paper, then any supplements):\n<<<\n{paper}\n>>>\n\n"
    rest_part = f"{JUDGE_RULES}\n\nANSWERS TO COMPARE:\n{json.dumps(items, ensure_ascii=False, indent=1)}"
    return paper_part, rest_part
