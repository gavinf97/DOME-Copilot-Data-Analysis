"""Shared pieces for the judges: fields, questions, answers, paper text, JSON parsing.

Model calls go only through spend.py, which holds every money check."""

import json
import re
import subprocess
from pathlib import Path

import yaml

REVISION = Path(__file__).resolve().parents[1]
DATA = REVISION.parent  # the analysis repository
QUESTIONNAIRE = Path(__file__).resolve().parent / "dome-questionnaire.yml"
SECTIONS = ("dataset", "optimization", "model", "evaluation")
NOT_ENOUGH = "Not enough information is available"
PAPER_CHARS = 200_000  # about 50,000 tokens; longer papers are cut and the cut is recorded
PDF_FOLDERS = {
    "holdout": DATA / "DOME_Registry_222_PMCID_PDFs_PMC_Full_Text_and_Supplementary",
    "registry": DATA / "DOME_Registry_222_PMCID_PDFs_PMC_Full_Text_and_Supplementary",
    "positive": DATA / "Positive_1012_PDFs_PMCID_Full_Text_and_Supplementary",
    "negative": DATA / "Negative_1012_PDFs_PMCID_Full_Text_and_Supplementary",
}
TEXT_CACHE = {"holdout": "222", "registry": "222", "positive": "pos", "negative": "neg"}


def questions() -> dict[str, list[str]]:
    """The 21 DOME fields with their checklist questions, in DOME order."""
    raw = yaml.safe_load(QUESTIONNAIRE.read_text())
    found = {}
    for section in SECTIONS:
        for name, field in raw[section].items():
            found[f"{section}/{name}"] = [q["question"] for q in field.get("questions", [])]
    return found


FIELDS = list(questions())


def answers(path: Path) -> dict[str, str]:
    """The 21 answers of an entry, whether flat (v0, v2: "dataset/provenance") or DOME schema v1.0.0."""
    entry = json.loads(path.read_text())
    flat = {}
    for field in FIELDS:
        section, name = field.split("/")
        value = entry.get(field)
        if value is None and isinstance(entry.get(section), dict):
            value = entry[section].get(name)
        flat[field] = "" if value is None else str(value)
    return flat


def plain(text: str) -> str:
    """Strip Markdown so that style does not give away who wrote an answer."""
    text = re.sub(r"\*\*|__|`", "", text)
    text = re.sub(r"^\s*[*+-]\s+", "", text, flags=re.M)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{2,}", "\n", text).strip()


def paper_text(pmcid: str, source: str) -> tuple[str, bool]:
    """Main PDF then supplement PDFs as text, from the cache when there, else with pdftotext."""
    cached = REVISION / "raw/text" / TEXT_CACHE[source] / f"{pmcid}.txt"
    if cached.exists():
        text = cached.read_text(errors="ignore")
    else:
        folder = PDF_FOLDERS[source] / pmcid
        main = folder / f"{pmcid}_main.pdf"
        parts = []
        for pdf in [main, *sorted(p for p in folder.glob("*.pdf") if p != main)]:
            out = subprocess.run(["pdftotext", "-q", str(pdf), "-"], capture_output=True, timeout=120)
            label = "" if pdf == main else f"\n=== SUPPLEMENT: {pdf.name} ===\n"
            parts.append(label + out.stdout.decode("utf8", "ignore"))
        text = "".join(parts)
    return text[:PAPER_CHARS], len(text) > PAPER_CHARS


def parse_json(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
    return None
