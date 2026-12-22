"""List the number tokens of the paper build that cannot be traced to Revision_2026/numbers.tsv.

Input
    The paper build scripts (read only): ~/PhD_Code/dome-copilot-paper-2026/build/*.py, or the folder given with
    --paper. A number token is written there as ⟦key⟧ or ⟦key|format⟧; table tokens (⟦T:...⟧) are skipped.
    The last build's trace, out/bmp/number_trace.tsv in the paper folder, when present: the value and source of each
    key the build resolved, including keys the build computes itself from the result JSON files.
    numbers.tsv in Revision_2026/ (made by stats/numbers_all.py).
Output (printed, nothing is written)
    One line per token key, in four groups:
      in numbers.tsv              the key itself is in numbers.tsv
      same value in numbers.tsv   the build computes the key; its last value is in numbers.tsv under the keys shown,
                                  from the same result file family (a lead, not proof: a small count can match
                                  another key by chance)
      value not in numbers.tsv    the build computes the key, but its value was not found in numbers.tsv
      open                        no value anywhere: neither in numbers.tsv nor in the last build
Exit
    0, so the check only lists for now (the judge numbers are still open). With --strict it exits 1 when any key is
    open or its value is not in numbers.tsv.
Run
    python stats/check_numbers.py [--paper PATH] [--strict]
"""
import argparse, csv, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NUMBERS = ROOT / "numbers.tsv"
TOKEN = re.compile(r"⟦([^⟧|]+)(?:\|([^⟧]+))?⟧")
KEY = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z0-9_]+)+$")
# The paper's short key prefixes and the result files their values come from.
FAMILY = {"h": ("human30_corrected", "rerate/"), "h28": ("human28",), "h30": ("human30",), "ex": ("human28", "human30"), "g": ("gate",), "u": ("urls",),
          "x": ("extraction",), "s": ("supplements",), "p": ("v0v2",), "obs": ("observatory",),
          "hc": ("human_side_check",), "j": ("results/judges/",), "r": ("results/rerun/", "raw/rerun"),
          "reg": (), "s2": (), "s3": ()}


def as_float(value: str):
    s = value.replace(",", "").replace("%", "").strip()
    m = re.fullmatch(r"(-?[\d.]+) x 10<sup>(-?\d+)</sup>", s)
    if m:
        s = f"{m.group(1)}e{m.group(2)}"
    try:
        return float(s), s
    except ValueError:
        return None, s


def same_value(paper: str, table: str) -> bool:
    if paper.strip() == table.strip():
        return True
    parts_p, parts_t = re.split(r" to ", paper), re.split(r" to ", table)
    if len(parts_p) != len(parts_t):
        return False
    for a, b in zip(parts_p, parts_t):
        fa, sa = as_float(a)
        fb, _ = as_float(b)
        if fa is None or fb is None:
            if a.strip() != b.strip():
                return False
            continue
        mant = sa.split("e")[0]
        decimals = len(mant.split(".")[1]) if "." in mant else 0
        exp = int(sa.split("e")[1]) if "e" in sa else 0
        if abs(fa - fb) > 0.5 * 10 ** (exp - decimals) + 1e-12:
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default=str(Path.home() / "PhD_Code/dome-copilot-paper-2026"))
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    paper = Path(args.paper).expanduser()

    keys = {}
    for py in sorted((paper / "build").glob("*.py")):
        for m in TOKEN.finditer(py.read_text(encoding="utf-8")):
            key = m.group(1).strip()
            if KEY.match(key):
                keys.setdefault(key, set()).add(py.name)
    with NUMBERS.open(newline="") as fh:
        table = list(csv.DictReader(fh, delimiter="\t"))
    by_key = {r["key"]: r for r in table}
    trace = {}
    trace_file = paper / "out" / "bmp" / "number_trace.tsv"
    if trace_file.exists():
        with trace_file.open(newline="") as fh:
            trace = {r["key"]: r for r in csv.DictReader(fh, delimiter="\t")}

    groups = {"in numbers.tsv": [], "same value in numbers.tsv": [], "value not in numbers.tsv": [], "open": []}
    for key in sorted(keys):
        files = ", ".join(sorted(keys[key]))
        if key in by_key:
            groups["in numbers.tsv"].append(f"{key} = {by_key[key]['value']}  ({by_key[key]['result_file']})")
        elif key in trace:
            value = trace[key]["value"]
            family = FAMILY.get(key.split(".")[0], ())
            hits = [r["key"] for r in table if any(f in r["result_file"] for f in family) and same_value(value, r["value"])]
            if hits:
                more = f" and {len(hits) - 3} more" if len(hits) > 3 else ""
                groups["same value in numbers.tsv"].append(f"{key} = {value}  as {', '.join(hits[:3])}{more}")
            else:
                groups["value not in numbers.tsv"].append(f"{key} = {value}  (build: {trace[key]['source']})")
        else:
            groups["open"].append(f"{key}  (used in {files})")

    print(f"{len(keys)} number tokens in {paper / 'build'}; numbers.tsv has {len(table)} keys; "
          f"last build trace: {'found' if trace else 'not found'}. A value match is a lead, not proof: "
          "a small count can match another key by chance.")
    for name, lines in groups.items():
        print(f"\n## {name}: {len(lines)}")
        for line in lines:
            print(f"  {line}")
    bad = len(groups["open"]) + len(groups["value not in numbers.tsv"])
    if args.strict and bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
