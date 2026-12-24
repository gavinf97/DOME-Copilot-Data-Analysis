"""Which version of the Copilot answers did the rater see in the 30-paper human evaluation?

Input
    Human_30_Copilot_vs_Human_Evaluations_Interface/evaluation_results.tsv: column Value_B_Copilot holds the Copilot text
    the rater saw for each paper and field.
    The processed JSON of the 222 papers for the first development prototype (v0) and the final system (v2).
Test
    For every paper and field, is the Copilot text equal to the v0 text, the v2 text, both or neither? Equal means identical
    after collapsing white space. The 21 DOME fields are counted on their own; the 6 publication fields (title, authors and
    so on) are metadata and are listed apart.
Output
    results/human_copilot_version.md and results/human_copilot_version.json
Backs in the paper
    The statement that the human comparison used the first development prototype, not the final system.
Run
    python stats/human_copilot_version.py
"""
import sys
from collections import Counter
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, load_set, md_table, save

EVAL = DATA / "Human_30_Copilot_vs_Human_Evaluations_Interface" / "evaluation_results.tsv"


def squeeze(s): return " ".join(str(s).split())


ev = pd.read_csv(EVAL, sep="\t", dtype=str, keep_default_na=False)
v0, v2 = load_set("222_v0"), load_set("222_v2")
rows = []
for r in ev.itertuples():
    a = squeeze(r.Value_B_Copilot)
    t0 = squeeze(v0.get(r.PMCID, {}).get(r.Field, "")); t2 = squeeze(v2.get(r.PMCID, {}).get(r.Field, ""))
    same0, same2 = a == t0, a == t2
    rows.append({"pmcid": r.PMCID, "field": r.Field, "publication": r.Field.startswith("publication/"),
                 "version": "both" if same0 and same2 else "v0" if same0 else "v2" if same2 else "neither"})
df = pd.DataFrame(rows)
res = {"papers": int(df.pmcid.nunique()), "rows": len(df)}
for name, d in (("dome_fields_21", df[~df.publication]), ("publication_fields", df[df.publication]), ("all_rows", df)):
    c = Counter(d.version)
    res[name] = {"rows": len(d), **{k: c.get(k, 0) for k in ("v0", "v2", "both", "neither")}}
# in the 21 DOME fields, how many papers have any answer equal to v2 only?
dome = df[~df.publication]
res["papers_with_a_v2_only_answer"] = int(dome[dome.version == "v2"].pmcid.nunique())
res["papers_with_a_neither_answer"] = int(dome[dome.version == "neither"].pmcid.nunique())

d21 = res["dome_fields_21"]
md = ["# Which Copilot version the rater saw", "",
      f"Source: `evaluation_results.tsv`, {res['papers']} papers x 27 fields = {res['rows']} rows. The Copilot text of each row is compared with the processed JSON of the first development prototype (v0) and the final system (v2), after collapsing white space.", "",
      md_table(["Rows", "Equal to v0 only", "Equal to v2 only", "Equal to both", "Equal to neither"],
               [[f"21 DOME fields ({d21['rows']})", d21["v0"], d21["v2"], d21["both"], d21["neither"]],
                [f"6 publication fields ({res['publication_fields']['rows']})", *[res["publication_fields"][k] for k in ("v0", "v2", "both", "neither")]],
                [f"All rows ({res['all_rows']['rows']})", *[res["all_rows"][k] for k in ("v0", "v2", "both", "neither")]]]), "",
      f"In the 21 DOME fields, {d21['v0']} of {d21['rows']} Copilot texts ({100 * d21['v0'] / d21['rows']:.1f}%) equal the first development prototype and {d21['v2']} ({100 * d21['v2'] / d21['rows']:.1f}%) equal the final system. "
      f"{d21['neither']} equal neither version (in {res['papers_with_a_neither_answer']} papers).", ""]
save("human_copilot_version", res, "\n".join(md))
print(res)
