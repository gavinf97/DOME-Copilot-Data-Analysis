"""Check that the gate-off runs reproduce the final system: compare control papers with their
existing final-system outputs, on the 21 DOME fields, with the measures of rerun/analyse_runs.py.

    python3 rerun/gate_off_compare.py PMC10316696 PMC10603766

Writes results/gate_off/controls.md. The AlphaFold 2 reruns give the yardstick: two runs of the
official Copilot differ by a mean normalised edit distance of 0.319 (ROUGE-L F1 0.717), and run 1
against the earlier final-system output by 0.372 (0.672).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_runs import lev, rouge_l_f1  # noqa: E402

REV = Path(__file__).resolve().parents[1]
V2_DIR = REV.parent / "Copilot_Processed_Datasets_JSON" / "Copilot_222_v2_Processed_2026-03-02"
CTRL = REV / "results" / "gate_off" / "controls"


def main(pmcids):
    rows, all_lev, all_rl = [], [], []
    for p in pmcids:
        old = json.loads((V2_DIR / f"{p}.json").read_text())
        new = json.loads((CTRL / f"{p}.json").read_text())
        keys = [k for k in old if not k.startswith("publication/")]
        ls = [lev(old[k], new[k]) for k in keys]
        rs = [rouge_l_f1(old[k], new[k]) for k in keys]
        all_lev += ls
        all_rl += rs
        rows.append(f"| {p} | {len(keys)} | {sum(ls) / len(ls):.3f} | {sum(rs) / len(rs):.3f} |")
    out = [
        "# Gate-off runs: control papers",
        "",
        "Two Registry papers that the final system answered in March 2026 were run again with the gate-off script. "
        "The table compares the new drafts with the March outputs on the 21 DOME fields.",
        "",
        "| Paper | Fields | Mean edit distance | Mean ROUGE-L F1 |",
        "|---|---|---|---|",
        *rows,
        f"| All | {len(all_lev)} | {sum(all_lev) / len(all_lev):.3f} | {sum(all_rl) / len(all_rl):.3f} |",
        "",
        "Yardstick from the ten AlphaFold 2 runs of the official Copilot (results/rerun/summary.md): "
        "0.319 and 0.717 between runs, 0.372 and 0.672 for run 1 against the earlier final-system output.",
    ]
    (CTRL / "controls.md").write_text("\n".join(out) + "\n")
    with (CTRL.parent / "numbers_gate_off.tsv").open("w") as f:
        f.write("key\tvalue\tnote\tscript\tresult_file\n")
        f.write(f"go.control_edit\t{sum(all_lev) / len(all_lev):.2f}\tmean edit distance, gate-off drafts of the control papers against their March outputs\tRevision_2026/rerun/gate_off_compare.py\tgate_off/controls/controls.md\n")
        f.write(f"go.control_rougel\t{sum(all_rl) / len(all_rl):.2f}\tmean ROUGE-L F1, same pairs\tRevision_2026/rerun/gate_off_compare.py\tgate_off/controls/controls.md\n")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1:])
