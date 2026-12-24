# DOME Copilot drafts for the 222 Registry papers

One JSON file per paper, named by PMCID.

| Folder | Contents |
|---|---|
| `Copilot_222_v0_Processed_2025-12-04` | first development prototype |
| `Copilot_222_v2_Processed_2026-03-02` | final system |
| the same names with `_Updated_Metadata` | the same answers, with the publication fields filled in from Europe PMC and NCBI |

For 24 papers the final-system files of 2 March 2026 hold no draft. Their final drafts are in [`Analysis/results/gate_off`](../Analysis/results/gate_off/), with the code version and settings. `final_drafts()` in `Analysis/stats/common.py` puts the 222 final drafts together, and the Zenodo archive holds them in one folder.
