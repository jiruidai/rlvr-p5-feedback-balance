# Results

| Path | Contents |
|---|---|
| `results.csv` | every score in one file: one row per model, data set, condition and metric, with its 95% bootstrap interval over problems |
| `report_numbers.json` | other quoted numbers: paired differences, splits of the Pass@1 change, counts of problems |
| `scores/<model>/<data set>/` | Pass@1, Pass@5 and Pass@10 per condition, one file per token budget, and `per_problem.csv` |
| `analysis/<model>/<data set>/` | bootstrap intervals, per-problem transitions and the mean scores per condition |
| `analysis/outcomes/` | how the responses end: correct, wrong, truncated, in a repetition loop |
| `analysis/levels/` | MATH-500 scores by difficulty level |
| `figures/` | figures drawn from the scores |

A condition is `sft` (the supervised starting point) or `a<weight>` (GRPO with that feedback weight). A budget
is `none`, `1L`, `4L` or `8L`, with L = 3,072 tokens. Shares and scores are fractions, not percentages.

`analysis/qwen2.5-1.5b/math500/decision.json` compares reward-only with penalty-only training by the rules in
`llm/hypotheses.py`, which were fixed before the test sets were read.

The folders named `qwen2.5-math-1.5b` hold a reference run of Qwen2.5-Math-1.5B, tested zero-shot with the same
prompt and decoding. This model is not trained in this project.

The sampled responses themselves (585 MB) are not in the repository. The main [README](../README.md) gives the
commands that produce these files.
