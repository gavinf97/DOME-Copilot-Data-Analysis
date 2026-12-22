# Free analyses: comparison with the first bench results

The free analyses were first run in a separate working folder (the bench) and then ported into `Revision_2026/stats/`.
This note compares the ported results in `results/` with the bench results, file by file. Byte comparison was done with
`cmp`, and the JSON files were compared key by key.

## Summary

No number that was in the bench results has changed. Every difference is an addition (new keys, columns or a third
parser), a pinned sample, a corrected file path or a reworded sentence.

| Result | Markdown | JSON | What differs |
|---|---|---|---|
| human30 | identical | identical | nothing |
| v0v2 | identical | identical | nothing |
| text_cache | identical | identical | nothing |
| supplements | one sentence reworded | identical | wording only |
| gate | changed | changed | bootstrap 95% intervals added for F1 and MCC; sample file path |
| urls | changed | 138 keys added | columns for "invisible characters removed" added; no value changed |
| extraction | changed | changed | pypdfium2 added as a third parser; sample pinned; no pypdf or pdftotext value changed |

## Details

**human30, v0v2, text_cache.** The markdown and JSON files are byte for byte the same as the bench files.

**supplements.** The JSON is identical. One sentence of the markdown was reworded: "Non-PDF files inside the folders:
0 (only the README.md per set, none per paper)" now reads "Non-PDF files inside the paper folders: 0 (the only other
file in each set folder is README.md)". The count is the same.

**gate.** Four keys were added to the JSON: `mcc_pooled_ci95` and `f1_pooled_ci95`, and the same two intervals for the
1,012 against 1,012 comparison. The point values are unchanged (F1 0.8260, MCC 0.5771; 1,012 against 1,012: F1 0.8061,
MCC 0.5876). The sample of 100 negatives that passed the gate now sits at `results/negatives_passed_sample100.tsv`
(bench: `sample/negatives_passed_sample100.tsv`); the two files are byte identical.

**urls.** All 138 JSON differences are added keys: four per field and per group for the count and share of items found
once invisible characters are removed (zero-width spaces, soft hyphens and byte order marks), and a `clean` entry for
each of the 30 listed examples. In the markdown tables every column that was in the bench file holds the same value; the
new columns are appended. The scope sentence gains one sentence that explains the new columns. With invisible characters
removed, the share of items found word for word rises from 64.2% to 80.0% (unique items per paper from 75.1% to 81.6%).

**extraction.** The ported script pins the 30-paper sample in the script, and reads the PDFs with pypdfium2 as well
when that package is installed. Compared by paper and parser, all 60 pypdf and pdftotext rows of the bench are present
and equal, and the pypdf and pdftotext summaries are equal. The 30 pypdfium2 rows and the pypdfium2 summary are new.
The markdown gains the sentence "the sample is pinned in the script" and a third table column. Without the pin, a fresh
draw today would choose 2 other papers, because PMC7333383 and PMC11512451 failed to download on the day of the draw
and return XML now; that draw gives slightly different numbers (pypdf token recall 98.3%, sentences intact 45.2%,
hyphenation splits 1,958 in total). The pinned sample keeps the numbers of the first run.

## Changes to the scripts that do not change results

- `stats/extraction.py`: pypdf 7.4.2 stops on one content stream of PMC7876317 at its default parsing limit; the script
  raises that limit so the paper parses as it did in the bench.
- `stats/human30_clmm.R`: the `converged` flag was always TRUE because of a stray `|| TRUE`; it now reports the real
  optimiser status. The model still converges, so the reported values are unchanged.
- The other scripts in `stats/` gained header comments (input, output, what each number backs in the paper), explicit
  imports and small refactors. `stats/textcache.py` can write to another folder, so the cache can be rebuilt and
  compared without touching the one in use. The code changes in `gate.py`, `urls.py` and `supplements.py` add the new
  intervals, columns and sentence listed above.

## Results with no bench counterpart

These were added after the bench and have nothing to compare against: `human28`, `human_side_check`,
`human_copilot_version`, `urls_handcheck`, `observatory_count`, `corpus_ids` and `numbers_free.tsv`.
