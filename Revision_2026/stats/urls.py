"""Are the URLs, DOIs and accessions in the final system's answers present in the paper text?

Input
    Processed v2 JSON of the 222 registry papers and the 1,012 positives (papers that pass the gate only, 21 DOME fields)
    and the pdftotext cache raw/text/<222|pos>/<PMCID>.txt (main PDF plus supplement PDFs, git-ignored; stats/textcache.py).
Items checked
    URLs (any scheme, plus bare github.com, zenodo.org, figshare.com, doi.org, gitlab.com), DOIs outside URLs,
    GEO (GSE/GSM), SRA (SRR/SRP/PRJNA), PDB ids after the word PDB, UniProt accessions after the word UniProt.
Matching
    Whitespace removed and lowercase on both sides, so a URL split over a line break still matches ("verbatim").
    "Lenient" also ignores the scheme, www., a trailing slash and .git.
    "Invisible characters removed" also drops the format characters that pdftotext leaves inside typeset URLs (zero-width
    spaces U+200B, soft hyphens U+00AD, byte order marks). The first run did not do this, so its verbatim numbers
    understate the share found; both are reported.
Output
    results/urls.md and results/urls.json, including 30 random not-found items of the first run (seed 20261221) that
    stats/urls_handcheck.py reads for the hand review.
Backs in the paper
    Share of links and identifiers found word for word in the paper text. First run: 64.2% of 3,031 mentions (84.4% for
    the 222, 57.4% for the positives; GEO, SRA, PDB and DOIs 100%). With invisible characters removed: 80.0%.
    Caveat: the cache comes from pdftotext, not from pypdf, which the final system used, so an item can be missing here
    that the model saw.
Run
    python stats/urls.py     (after stats/textcache.py has filled raw/text)
"""
import random, re, sys, unicodedata
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import RAW, SEED, dome_fields, is_rejected, load_set, md_table, save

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

def build_records(sets=None):
    """One record per item mention in a v2 answer (papers with a draft and a text cache), with the three match results.
    sets: {"222": drafts} to use these drafts only; default both stored sets."""
    rec = []
    for key, d in (sets or {"222": load_set("222_v2"), "pos": load_set("pos_v2")}).items():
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

def main():
    rec = build_records()

    def block(rs):
        n = len(rs); v = sum(r["verbatim"] for r in rs); l = sum(r["lenient"] for r in rs); c = sum(r["clean"] for r in rs)
        u = {(r["pmcid"], r["kind"], squash(r["item"])) for r in rs}
        uv = {(r["pmcid"], r["kind"], squash(r["item"])) for r in rs if r["verbatim"]}
        uc = {(r["pmcid"], r["kind"], squash(r["item"])) for r in rs if r["clean"]}
        return {"mentions": n, "found_verbatim": v, "pct_verbatim": 100 * v / n if n else None, "found_lenient": l,
                "pct_lenient": 100 * l / n if n else None, "unique_per_paper": len(u), "unique_found_verbatim": len(uv),
                "pct_unique_verbatim": 100 * len(uv) / len(u) if u else None,
                "found_invisible_removed": c, "pct_invisible_removed": 100 * c / n if n else None,
                "unique_found_invisible_removed": len(uc), "pct_unique_invisible_removed": 100 * len(uc) / len(u) if u else None}

    res = {"total": block(rec), "by_set": {}, "by_kind": {}, "by_field": {}, "papers_with_any_item": len({(r['set'], r['pmcid']) for r in rec})}
    for k in ("222", "pos"): res["by_set"][k] = block([r for r in rec if r["set"] == k])
    for k in sorted({r["kind"] for r in rec}): res["by_kind"][k] = block([r for r in rec if r["kind"] == k])
    for k in sorted({r["field"] for r in rec}): res["by_field"][k] = block([r for r in rec if r["field"] == k])
    miss = [r for r in rec if not r["verbatim"]]
    ex = random.Random(SEED).sample(miss, min(30, len(miss)))
    res["examples_not_found"] = [{k: r[k] for k in ("set", "pmcid", "field", "kind", "item", "lenient", "clean")} for r in ex]

    f1 = lambda b: [b["mentions"], b["found_verbatim"], f"{b['pct_verbatim']:.1f}", f"{b['pct_lenient']:.1f}", b["unique_per_paper"], f"{b['pct_unique_verbatim']:.1f}",
                    b["found_invisible_removed"], f"{b['pct_invisible_removed']:.1f}", f"{b['pct_unique_invisible_removed']:.1f}"]
    H = ["Mentions", "Found verbatim", "% verbatim", "% lenient", "Unique per paper", "% unique verbatim",
         "Found, invisible characters removed", "% found, invisible characters removed", "% unique found, invisible characters removed"]
    md = ["# URLs, DOIs and accessions in v2 answers vs the paper text", "",
          "Scope: v2 answers of the 222 and the 1,012 positives that pass the gate, 21 DOME fields. Items: URLs (any scheme, plus bare github.com, zenodo.org, figshare.com, doi.org, gitlab.com), "
          "DOIs (10.xxxx/...) outside URLs, GEO (GSE/GSM), SRA (SRR/SRP/PRJNA), PDB ids only after the word PDB, UniProt accessions only after the word UniProt. "
          "Text searched: the pdftotext cache (main PDF plus supplement PDFs). Comparison removes all whitespace and lowercases both sides and strips trailing punctuation from the item, so a URL split across a line break still matches. "
          "'Lenient' also ignores http(s)://, www., a trailing slash and .git. A mention is one item in one field answer; 'unique' counts each item once per paper. "
          "'Invisible characters removed' also drops zero-width spaces, soft hyphens and byte order marks (Unicode category Cf) on both sides; pdftotext leaves them inside typeset URLs, and the first run did not remove them. "
          "The text cache comes from pdftotext, not the pypdf parser that v2 used, so an item can be missing here that the model saw.", "",
          md_table(["Group"] + H, [["All", *f1(res["total"])]] + [[f"Set {k}", *f1(b)] for k, b in res["by_set"].items()]), "",
          "## By kind", "", md_table(["Kind"] + H, [[k, *f1(b)] for k, b in res["by_kind"].items()]), "",
          "## By field", "", md_table(["Field"] + H, [[k, *f1(b)] for k, b in res["by_field"].items()]), "",
          f"## Up to 30 items not found (random, seed {SEED}; {len(miss)} not found in total)", "",
          md_table(["Set", "PMCID", "Field", "Kind", "Item", "Found leniently", "Found, invisible characters removed"], [[e["set"], e["pmcid"], e["field"], e["kind"], "`" + e["item"][:100] + "`", e["lenient"], e["clean"]] for e in res["examples_not_found"]]), ""]
    save("urls", res, "\n".join(md))
    print(res["total"], res["by_kind"].keys())

if __name__ == "__main__":
    main()
