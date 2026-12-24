"""Rules that find links and identifiers in an answer and look them up in the paper text. Used by stats/urls_222.py.

Items checked
    URLs (any scheme, plus bare github.com, zenodo.org, figshare.com, doi.org, gitlab.com), DOIs outside URLs,
    GEO (GSE/GSM), SRA (SRR/SRP/PRJNA), PDB ids after the word PDB, UniProt accessions after the word UniProt.
Matching
    Whitespace removed and lowercase on both sides, so a URL split over a line break still matches ("verbatim").
    "Lenient" also ignores the scheme, www., a trailing slash and .git.
    "Clean" also drops the invisible characters that pdftotext leaves inside typeset URLs (zero-width spaces U+200B,
    soft hyphens U+00AD, byte order marks).
    The text comes from the pdftotext cache raw/text/222 (stats/textcache.py), not from pypdf, which the final system
    used, so an item can be missing here that the model saw.
"""
import re, sys, unicodedata
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import RAW, dome_fields, is_rejected

URL = re.compile(r"(?:https?://|www\.)[^\s<>\"'`]+|\b(?:github\.com|zenodo\.org|figshare\.com|doi\.org|gitlab\.com)/[^\s<>\"'`]+", re.I)
DOI = re.compile(r"\b10\.\d{4,9}/[^\s<>\"'`]+", re.I)
GEO = re.compile(r"\bGS[EM]\d{3,}\b")
SRA = re.compile(r"\b(?:SRR|SRP|PRJNA)\d{4,}\b")
PDB = re.compile(r"\bPDB(?:\s*(?:ID|IDs|code|codes|entry|entries|accession))?\s*[:=]?\s*\(?([1-9][A-Za-z0-9]{3})\b")
UNIPROT = re.compile(r"\bUniProt(?:KB)?(?:\s*(?:ID|accession|entry))?\s*[:=]?\s*\(?([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})\b")
TRAIL = ".,;:)]}*'\"`>_"

def clean(s):
    """Drop markdown bold marks and trailing punctuation (also a dangling '](' of a markdown link)."""
    s = s.replace("**", "")
    while s and (s[-1] in TRAIL or s.endswith("](")): s = s[:-1]
    return s

def extract(text):
    items, rest = [], text
    for m in URL.finditer(text):
        u = clean(m.group(0)); l = u.lower()
        kind = "github" if "github.com" in l else "zenodo" if "zenodo" in l else "figshare" if "figshare" in l else "url_other"
        if u: items.append((kind, u))
    rest = URL.sub(" ", text)
    items += [("doi", clean(m.group(0))) for m in DOI.finditer(rest)]
    items += [("geo", m.group(0)) for m in GEO.finditer(rest)]
    items += [("sra", m.group(0)) for m in SRA.finditer(rest)]
    items += [("pdb", m.group(1)) for m in PDB.finditer(rest)]
    items += [("uniprot", m.group(1)) for m in UNIPROT.finditer(rest)]
    return items

def squash(s): return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s)).lower()
def squash_clean(s):
    """squash() that also drops invisible format characters (Unicode category Cf: zero-width spaces, soft hyphens, BOM)."""
    s = "".join(ch for ch in unicodedata.normalize("NFKC", s) if unicodedata.category(ch) != "Cf")
    return re.sub(r"\s+", "", s).lower()
def core(s):  # lenient form: no scheme, no www, no trailing slash or .git
    s = re.sub(r"^(?:https?://)?(?:www\.)?", "", s); return re.sub(r"(?:\.git)?/*$", "", s)

def build_records(sets):
    """One record per item mention in a final-system answer (papers with a draft and a text cache), with the three match results.
    sets: {"222": drafts}."""
    rec = []
    for key, d in sets.items():
        for p, r in d.items():
            if is_rejected(r): continue
            f = RAW / "text" / key / f"{p}.txt"
            if not f.exists(): continue
            raw = f.read_text(errors="replace")
            t, tc = squash(raw), squash_clean(raw)
            for fld in dome_fields(r):
                for kind, item in extract(str(r[fld])):
                    q = squash(item).rstrip(TRAIL)
                    rec.append({"set": key, "pmcid": p, "field": fld, "kind": kind, "item": item, "verbatim": q in t,
                                "lenient": core(q) in t, "clean": squash_clean(item).rstrip(TRAIL) in tc})
    return rec
