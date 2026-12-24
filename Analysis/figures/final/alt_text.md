# Alt text for the figures

One alt text per figure, two plain sentences. Figures that are not listed here (Fig1, Fig2, Fig4) were not made by the figure agent.

## Fig3

Flow diagram of the study from left to right: a benchmark dataset of 222 publications is processed by the first development prototype, 30 papers are compared manually with the human entries, and the checks lead to a refined final system that processes all 222 publications again. Four stacked boxes on the right list the evaluation of the final system (three blind LLM judges, reproducibility, pipeline checks and similarity metrics), with development papers drawn as solid boxes and held-out papers as dashed boxes.

## SuppFig1_1

Twenty-one horizontal bars, one for each DOME field of the AlphaFold 2 paper, are grouped under Dataset, Optimization, Model and Evaluation and coloured by the manual review rating of DOME Copilot against the human entry. Five fields are rated DOME Copilot better, twelve tie at high quality, four are rated human better and none tie at low quality.

## SuppFig1_2

Bar chart of the number of DOME fields of the AlphaFold 2 paper in each of the four manual review ratings. DOME Copilot is better in 5 fields, the two entries tie at high quality in 12, the human entry is better in 4 and no field ties at low quality.

## SuppFig4_1

Violin plots with box plots and one dot per held-out paper show the BERTScore between DOME Copilot and the human entries for each of the 21 DOME fields, in four panels for Dataset, Optimization, Model and Evaluation. Median scores lie between 36 and 47 percent in every field, and the number of papers with a score ranges from 154 to 192 per field.

## SuppFig4_2

Box plots with outlier dots show the BLEU, METEOR and ROUGE-L scores between DOME Copilot and the human entries for each of the 21 DOME fields, in four panels for Dataset, Optimization, Model and Evaluation. BLEU scores are close to zero in almost every field, and the medians of METEOR and ROUGE-L stay below 21 percent.

## Fig5

Schematic in four columns: an author signs in to the official DOME Registry with ORCID and uploads the manuscript, supplements and DOI; the Copilot service on AI4EOSC drafts the 21 DOME fields; the author reviews, edits and saves the entry in the Registry; EBI Search indexes it, and Europe PMC will link to it from the article from 2027. A dashed box below notes that the open code and Docker image let others run their own copy of the service.

## Fig6

Top panel: 21 stacked horizontal bars, one per DOME field grouped by section, give the number of the 30 papers the curator rated DOME Copilot better, tie at high quality, human better or tie at low quality, with DOME Copilot better the largest part in most fields. Bottom panel: mean preference scores with 95% intervals for the curator, the three LLM judges and their majority, all above zero except DeepSeek V4 Flash, whose interval includes zero.

## Fig7

Left panel: 21 stacked horizontal bars give the number of the 192 held-out papers in each rating of the judge majority for the final system, plus papers without a majority, with DOME Copilot better the largest part in most fields. Right panel: one marker per judge and field shows its sufficiency, mostly between 50 and 90 percent.
