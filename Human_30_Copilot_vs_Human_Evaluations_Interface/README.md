# Manual review of 30 papers

The interface and the ratings of the manual review, in which a curator compared the first development prototype with the human Registry entries.

- `evaluation_app.py`: the rating window (Tkinter).
- `evaluation_results.tsv`: the ratings as first made.
- `30_papers_metadata.tsv`: the 30 papers.

**The paper uses the corrected ratings in [`Analysis/rerate/evaluation_results_30_corrected.tsv`](../Analysis/rerate/).** In the first ratings, the human text shown for PMC2752621 and PMC3967921 belonged to other papers, so both papers were rated again. The statistics are in [`Analysis/results/human30_corrected.md`](../Analysis/results/human30_corrected.md).

## Run the interface

The source texts are in the Zenodo archive ([10.5281/zenodo.25614959](https://doi.org/10.5281/zenodo.25614959)), in `4_Manual_Review_30_Papers/evaluation_interface/source_texts`. Copy that folder here as `30_Evaluation_Source_JSONs_Human_and_Copilot_Including_PDFs`, then run:

```bash
python evaluation_app.py
```

Or with Docker on a Linux desktop:

```bash
docker build -t evaluation_app .
xhost +local:docker
docker run -it --rm -e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix -v "$(pwd)":/app evaluation_app
```

Ratings are saved to `evaluation_results.tsv`.
