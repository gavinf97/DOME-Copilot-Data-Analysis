"""Classes of links that were not found in the paper text, and the evidence shown for each case. Used by stats/urls_222.py.

Classes (one per case)
    check_artefact               the address is in the paper and the check missed it: invisible characters, a space, hyphen or
                                 page header at a line break, a lost dot, or Markdown link syntax in the answer
    generic_or_truncated         the home page of a resource, or a cut form of an address, that the paper names or gives
    built_from_identifier        the standard link built from an accession or DOI that the paper gives
    copy_error                   the paper's address with a small mistake in the model's copy
    only_in_supplement_or_figure the paper points to the resource, but the exact address may sit in a figure, an image or a
                                 non-PDF supplement that the text does not hold
    address_added                a specific page for a resource or tool that the paper names but gives no address for
    fabricated                   nothing in the paper leads to the address and the resource is not named
    "Unsupported" below means address_added plus fabricated: an address that the paper neither gives nor lets a reader derive.
    Whether such an address points to an existing page was not tested.
"""
import logging, re, sys
from pathlib import Path
from statsmodels.stats.proportion import proportion_confint
sys.path.insert(0, str(Path(__file__).parent))
from common import PDF_DIRS, RAW
from urls import TRAIL, squash_clean

CLASSES = {
    "check_artefact": "The address is in the paper and the check missed it (invisible characters, a space, hyphen or page header at a line break, a lost dot, or Markdown syntax in the answer)",
    "generic_or_truncated": "The home page of a resource, or a cut form of an address, that the paper names or gives",
    "built_from_identifier": "The standard link built from an accession or DOI that the paper gives",
    "copy_error": "The paper's address with a small mistake in the model's copy",
    "only_in_supplement_or_figure": "The paper points to the resource; the exact address may sit in a figure or a non-PDF supplement",
    "address_added": "A specific page for a resource or tool that the paper names but gives no address for; added by the model from its own knowledge",
    "fabricated": "Nothing in the paper leads to the address and the resource is not named: added by the model",
}
UNSUPPORTED = ("address_added", "fabricated")
GROUPS = {"In the paper, missed by the check": ("check_artefact",),
          "Generic, cut or derivable from the paper": ("generic_or_truncated", "built_from_identifier", "copy_error"),
          "Only in a supplement or figure": ("only_in_supplement_or_figure",),
          "Unsupported (likely fabrication)": UNSUPPORTED}
N_SAMPLE = 30


def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson")
    return [float(lo), float(hi)]


def host_of(item):
    s = re.sub(r"^[a-z]+://", "", item.strip(), flags=re.I)
    return re.split(r"[/?#]", re.sub(r"^www\.", "", s, flags=re.I))[0].lower()


def identifier_tokens(item):
    """Accession-like parts of a link: path segments and query values of 5 or more characters that hold a digit."""
    rest = re.sub(r"^[a-z]+://[^/]+", "", item, flags=re.I)
    return [t for t in re.split(r"[/?&=#]", rest) if len(t) >= 5 and re.search(r"\d", t)]


def longest_prefix(q, text):
    lo, hi = 0, len(q)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if q[:mid] in text: lo = mid
        else: hi = mid - 1
    return lo


def pypdf_text(key, pmcid):
    """Text of every PDF of the paper from pypdf (the parser the final system used), cached in raw/pypdf."""
    f = RAW / "pypdf" / key / f"{pmcid}.txt"
    if f.exists(): return f.read_text(errors="replace")
    from pypdf import PdfReader, overwrite_configuration
    overwrite_configuration(stream_parsing_work_maximum_count=100_000_000)
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    parts = []
    for pdf in sorted(p for p in (PDF_DIRS[key] / pmcid).iterdir() if p.suffix.lower() == ".pdf"):
        try: parts.append("\n".join((pg.extract_text() or "") for pg in PdfReader(str(pdf)).pages))
        except Exception: parts.append("")
    text = "\n".join(parts)
    f.parent.mkdir(parents=True, exist_ok=True); f.write_text(text)
    return text


def evidence(rec, answers):
    """Evidence for one not-found mention."""
    key, pmcid, item = rec["set"], rec["pmcid"], rec["item"]
    text = squash_clean((RAW / "text" / key / f"{pmcid}.txt").read_text(errors="replace"))
    q = squash_clean(item).rstrip(TRAIL)
    ans = answers[(key, pmcid, rec["field"])]
    py = squash_clean(pypdf_text(key, pmcid))
    host = squash_clean(host_of(item)) if rec["kind"] not in ("geo", "sra", "pdb", "uniprot", "doi") else ""
    ids = [squash_clean(t) for t in identifier_tokens(item)]
    lp = longest_prefix(q, text)
    pos = text.find(q[:lp]) if lp else -1
    ev = {"found_first_run": rec["verbatim"], "found_lenient": rec["lenient"], "found_invisible_removed": rec["clean"],
          "found_pypdf": q in py, "host_in_text": bool(host) and host in text, "identifier_in_text": any(t in text or t in py for t in ids),
          "prefix_chars_found": lp, "item_chars": len(q),
          "paper_continues": text[pos + lp: pos + lp + 40] if pos >= 0 and lp < len(q) else "", "answer_continues": q[lp: lp + 40],
          "mentions_in_answer": ans.count(item), "answer_chars": len(ans)}
    if ev["found_invisible_removed"] or ev["found_pypdf"]: ev["rule_class"] = "check_artefact"
    elif ev["identifier_in_text"]: ev["rule_class"] = "built_from_identifier"
    elif ev["found_lenient"]: ev["rule_class"] = "generic_or_truncated"
    else: ev["rule_class"] = "fabricated"
    return ev
