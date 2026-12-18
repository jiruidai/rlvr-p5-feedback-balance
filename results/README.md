# Results

| Path | Contents |
|---|---|
| `results.csv` | the results file of the final report: one row per model, data set, condition and metric, with its 95 % bootstrap interval over problems |
| `report_numbers.json` | the other numbers quoted in the report: paired differences, splits and counts |
| `scores/` | Pass@1, Pass@5 and Pass@10 per condition and token budget, and per problem |
| `analysis/` | bootstrap intervals, per-problem transitions, response outcomes, scores by difficulty level |
| `figures/` | the figures of the presentation |
| `banks/` | every sampled response (not in the submitted archive because of its size) |

In `results.csv`, `condition` is `sft` (the supervised starting point) or `a<weight>` (GRPO with that feedback
weight), and `budget` is `none`, `1L`, `4L` or `8L` with L = 3,072 tokens. Shares and scores are fractions.

The main `README.md` (Part 2, step 4) gives the commands that produce these files. Use a new output directory
for every run of the finite simulation.
