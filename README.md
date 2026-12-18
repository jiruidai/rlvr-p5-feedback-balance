# Learning from Correct and Incorrect Responses

Balancing rewards and penalties in RLVR for mathematical reasoning.

Reinforcement learning with verifiable rewards (RLVR) trains a language model on its own responses, which a
verifier marks as correct or incorrect. Training can reward the correct responses, penalize the incorrect ones,
or do both. This project asks how much a model should learn from each.

We add one weight α to GRPO and keep everything else fixed. At α = 1 the model learns only from rewards, at
α = 0 only from penalties, and α = 0.5 is standard GRPO. We train Qwen2.5-1.5B with five values of α from the
same supervised checkpoint, and then test the best weight on a 0.5B and a 3B model.

On MATH-500, the best tested weight puts most of the weight on penalties but keeps some reward (α = 0.25). It
raises Pass@1 from 36.1% to 47.3%, while reward-only training reaches 43.5%. Penalty-only training collapses
and solves no problem. With α = 0.25 a 3B model also improves, but a 0.5B model gets worse.

## Results

All scores are percentages. Pass@k is the probability that at least one of k sampled responses is correct.
"Truncated responses" is the share of MATH-500 responses that are cut at the token limit. **Bold** marks the
highest score in a column.

### Five feedback weights on Qwen2.5-1.5B

![Pass@1, Pass@5 and Pass@10 of Qwen2.5-1.5B on MATH-500 for the five feedback weights. Pass@1 is 43.5 with rewards only, 47.3 at α = 0.25 and 0 with penalties only; the SFT model scores 36.1.](results/figures/b_alpha.png)

| Training | MATH-500 Pass@1 | MATH-500 Pass@5 | MATH-500 Pass@10 | Truncated responses | GSM8K Pass@1 |
|---|---:|---:|---:|---:|---:|
| SFT (starting point) | 36.1 | 60.6 | 67.7 | 41.6 | 62.9 |
| α = 1 (rewards only) | 43.5 | 69.5 | 76.9 | 15.3 | 69.7 |
| α = 0.75 | 43.9 | 67.5 | 74.0 | 17.7 | 71.3 |
| α = 0.5 (standard GRPO) | 46.0 | 70.2 | **77.5** | 15.7 | **71.7** |
| α = 0.25 | **47.3** | **70.5** | 77.1 | 13.7 | 71.6 |
| α = 0 (penalties only) | 0 | 0 | 0 | 100 | 0 |

Every weight that keeps some reward improves on the supervised starting point (SFT). Pass@1 rises as more
weight goes to penalties, from 43.5 with rewards only to 47.3 at α = 0.25, a gain of 3.9 points (95% interval
2.6 to 5.1). At Pass@5 and Pass@10, the weights 0.25, 0.5 and 1 stay within 1.1 points of each other.

Most of the gain over SFT comes from finishing answers. A response is limited to 3,072 tokens, and the SFT
model does not finish 41.6% of its responses. Each run with some reward cuts this share to between 13.7% and
17.7%. These runs then differ mainly in how often a finished answer is correct: 51.3% at α = 1 and 54.8% at
α = 0.25.

Without any reward, the model stops solving problems. All 8,000 responses on MATH-500 and all 1,319 on GSM8K
run into the token limit, and every one of them ends in a repetition loop.

Before the experiments, we expected reward-only training to be best at Pass@1 and penalty-only training to be
best at Pass@10. The results do not support this.

### Token budget

Pass@10 assumes that ten responses can always be generated. With α = 0.25, ten responses take 15,883 tokens on
average, about 5.2 times the response limit L = 3,072. The table shows Qwen2.5-1.5B with α = 0.25 on MATH-500
when the tokens per problem are limited.

| Token budget per problem | Pass@1 | Pass@5 | Pass@10 |
|---|---:|---:|---:|
| 1L (3,072 tokens) | 47.3 | 55.2 | 55.2 |
| 4L (12,288 tokens) | 47.3 | 70.2 | 72.6 |
| 8L (24,576 tokens) | 47.3 | 70.5 | 76.9 |
| no budget | 47.3 | 70.5 | 77.1 |

A small budget quickly removes the benefit of sampling several responses. Pass@1 does not change, because one
response never exceeds L.

### Three model sizes

![Pass@1 before and after GRPO with α = 0.25. MATH-500: 13.3 to 7.7 at 0.5B, 36.1 to 47.3 at 1.5B, 49.1 to 59.0 at 3B. GSM8K: 29.3 to 15.8, 62.9 to 71.6, 80.2 to 82.4.](results/figures/f_scale.png)

| Model | Training | MATH-500 Pass@1 | MATH-500 Pass@5 | MATH-500 Pass@10 | Truncated responses | GSM8K Pass@1 |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | SFT | 13.3 | 34.3 | 44.7 | 43.0 | 29.3 |
| | α = 0.25 | 7.7 | 20.0 | 26.2 | 83.3 | 15.8 |
| Qwen2.5-1.5B | SFT | 36.1 | 60.6 | 67.7 | 41.6 | 62.9 |
| | α = 0.25 | 47.3 | 70.5 | 77.1 | 13.7 | 71.6 |
| Qwen2.5-3B | SFT | 49.1 | 70.6 | 76.4 | 41.0 | 80.2 |
| | α = 0.25 | 59.0 | 79.4 | 84.9 | 4.1 | 82.4 |

The 3B model improves much like the 1.5B model. Its Pass@1 on MATH-500 rises by 9.9 points (8.3 to 11.6),
against 11.2 points (9.7 to 12.7) at 1.5B.

The 0.5B model gets worse, by 5.6 points (4.5 to 6.8) on MATH-500 and by 13.5 points (10.8 to 16.3) on GSM8K.
Its failure resembles penalty-only training: the share of truncated responses rises from 43.0% to 83.3%. A
possible explanation is that most problems are hard for the 0.5B model. On hard problems, penalties add little
to the update, while a smaller α weakens the reward (see [Method](#method)). We did not test this explanation
with other weights at 0.5B.

### Reading the numbers

Each configuration was trained once. The intervals are 95% bootstrap intervals over test problems, with
differences paired by problem. They do not show the variation between training runs.

There is no validation set. We chose α = 0.25 for the 0.5B and 3B models from the MATH-500 scores of the 1.5B
model, so the 1.5B scores at α = 0.25 may be slightly optimistic.

[`results/results.csv`](results/results.csv) has every score with its interval. [`results/`](results/) also
has the scores per problem and the analysis files.

## Method

Each response gets two binary rewards. The accuracy reward r is 1 when the response finishes within the token
limit and its final boxed answer is equivalent to the reference, and 0 otherwise. The format reward f is 1
when the response follows the required `<think>` and `<answer>` structure.

GRPO compares a response with the other responses to the same problem. For a group of G responses, the
advantage of response i is the normalized reward. We scale it by the feedback weight α according to whether the
response is correct:

```math
\hat A_i = \frac{r_i - \bar r}{\sigma_r + \varepsilon},
\qquad
\tilde A_i = 2\,\bigl[\alpha\, r_i + (1-\alpha)(1-r_i)\bigr]\,\hat A_i
```

Correct responses are multiplied by 2α and incorrect ones by 2(1 − α). The weight is applied after the
normalization, because a constant added to the rewards beforehand would cancel out. The total absolute
advantage of a group does not depend on α, so the weight moves the signal between rewards and penalties
without changing its size.

The format reward enters through the same small term in every run:

```math
A_i = \tilde A_i + \beta\,\Phi_i, \qquad \beta = 0.1
```

Here Φ is the format reward minus its mean over the finished responses of the group, and 0 for a truncated
response.

**What α changes.** Take a problem that the model solves with probability p. In expectation, the update on
this problem is proportional to α/p + (1 − α)/(1 − p). Rewards contribute α/p, which grows as the problem gets
harder. Penalties contribute (1 − α)/(1 − p), which grows as the problem gets easier. More weight on rewards
therefore strengthens the update on problems the model rarely solves, and more weight on penalties strengthens
it on problems the model usually solves.

**Evaluation.**

- An answer is correct when the response stopped on its own and its last `\boxed{}` after `</think>` is
  equivalent to the reference. Equivalence is checked with Math-Verify. A response cut at the token limit
  counts as incorrect.
- Every MATH-500 problem gets 16 responses. With c correct responses, Pass@k is estimated without bias as
  1 − C(16 − c, k) / C(16, k).
- Under a token budget, the responses are used in order and each one costs its generated tokens. A response
  that does not fit in the remaining budget counts as incorrect and ends the sequence. The score is averaged
  exactly over all orders of the 16 responses.
- Every GSM8K problem gets one response, so GSM8K reports Pass@1 only.

## Setup

| Part | Setting |
|---|---|
| Models | Qwen2.5-1.5B with five weights; Qwen2.5-0.5B and Qwen2.5-3B with α = 0.25 |
| Supervised fine-tuning (SFT) | 5,000 verified solutions from OpenR1-Math-220k; all parameters, 2 epochs, learning rate 1e-5, batch size 16; LLaMA-Factory |
| RL | 2,000 problems from the MATH training set; LoRA of rank 64, 200 steps, learning rate 1e-5; 16 problems × 8 responses per step, temperature 1.0; open-r1 and TRL 0.18 |
| Response limit | L = 3,072 tokens, in training and in evaluation |
| Test sets | MATH-500 (500 problems) and the GSM8K test set (1,319 problems) |
| Decoding at test time | zero-shot, temperature 0.6, top-p 0.95; vLLM |
| Hardware | two RTX 4090 for the 0.5B and 1.5B models, four for the 3B model |

## Repository layout

| Path | Contents |
|---|---|
| `llm/` | answer checker (`math_answer.py`), data preparation, feedback weighting (`feedback_advantages.py`), Pass@k and token-budget metrics (`bank_metrics.py`) |
| `scripts/` | entry points: data preparation, checkpoint check, GRPO training, sampling, scoring, analysis, figures |
| `configs/` | data and prompt (`llm/data.json`), SFT (`llamafactory/`), GRPO (`grpo/`), DeepSpeed |
| `data/` | the four prepared data files |
| `results/` | scores, analysis files and figures of the reported runs ([guide](results/README.md)) |
| `src/`, `run_finite.py`, `notebooks/`, `tools/` | finite simulation of the policy-gradient estimator |
| `third_party/` | LLaMA-Factory `v0.9.4` and open-r1 (commit `5b6ff22`), with two additions listed under [Acknowledgements](#acknowledgements) |

## Running the code

### Installation

```bash
git clone https://github.com/jiruidai/rlvr-p5-feedback-balance.git
cd rlvr-p5-feedback-balance
bash scripts/setup_env.sh        # creates .venv with Python 3.11; safe to re-run
source .venv/bin/activate        # Windows Git Bash: source .venv/Scripts/activate
```

On Linux this installs torch 2.6.0 (CUDA 12.4), vLLM 0.8.5 and DeepSpeed 0.16.8, which training and
evaluation need. On Windows and macOS it installs CPU torch, which is enough for data preparation, the finite
simulation and the analysis scripts.

All versions are pinned in `requirements.txt` and follow open-r1. `scripts/grpo_feedback.py` overrides one
method of TRL 0.18.0 and refuses to run on another version.

### Statistics and figures from the stored scores

The scores of every reported run are in `results/scores`, so the statistics and the figures can be rebuilt
without a GPU.

```bash
python scripts/analyze_banks.py --scores results/scores/qwen2.5-1.5b/math500 --before sft \
    --modes a1.0 a0.75 a0.5 a0.25 a0.0 --endpoints a1.0 a0.0 \
    --compare sft a1.0 --compare sft a0.75 --compare sft a0.5 --compare sft a0.25 \
    --compare a1.0 a0.75 --compare a1.0 a0.5 --compare a1.0 a0.25 \
    --out results/rerun/qwen2.5-1.5b/math500               # a new folder
python scripts/make_figures.py --out results/figures       # rewrites the figures
```

The first command gives the same files as `results/analysis/qwen2.5-1.5b/math500`.

### Finite simulation

The first stage of the project studies the unnormalized estimator, which weights response i by
r − (1 − λ), for small softmax policies. Its mean and covariance are computed in closed form and checked by
enumerating every group of responses. The expected update is the same for every λ, and only the variance
changes. For the policy (0.1, 0.5, 0.4) with one correct response and groups of four, the covariance trace is
0.111 with penalties only, 0.027 with rewards only and 0.021 at the best weight, λ = 0.79.

```bash
python run_finite.py --config configs/raw-finite.json --out results/raw-001      # a new folder
```

The run writes `moments.csv`, `summary.json`, `arrays.npz` and `variance_and_learning.png`. The same analysis
is in `notebooks/01_raw_feedback.ipynb` (`pip install -r requirements-notebooks.txt`).

### Training and evaluation

These steps need a Linux server with NVIDIA GPUs. Run every command from the repository root.

**1. Data.** The prepared files are in `data/`.

| File | Source | Use |
|---|---|---|
| `data/sft/openr1_math_5k.json` | OpenR1-Math-220k | SFT: 5,000 solutions |
| `data/grpo/train.jsonl` | MATH training set | RL: 2,000 problems, sampled across the five difficulty levels |
| `data/eval/math500.jsonl` | MATH-500 | test |
| `data/eval/gsm8k_test.jsonl` | GSM8K test set | test, one response per problem |

Every SFT solution is at most 3,072 tokens long and was verified with the answer checker that the reward
uses. Problems that share an 8-gram with MATH or with the GSM8K test set were removed. To rebuild the files
from the pinned dataset revisions:

```bash
python scripts/prepare_data.py --overwrite     # downloads about 2.2 GB to data/raw and deletes it afterwards
```

**2. Base models.** Download them into `model/`. The revisions are pinned.

```bash
hf download Qwen/Qwen2.5-0.5B --revision 060db6499f32faf8b98477b0a26969ef7d8b9987 --local-dir model/Qwen2.5-0.5B   # 1.0 GB
hf download Qwen/Qwen2.5-1.5B --revision 8faed761d45a263340a0528343f099c05c9a4323 --local-dir model/Qwen2.5-1.5B   # 2.9 GB
hf download Qwen/Qwen2.5-3B   --revision 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b --local-dir model/Qwen2.5-3B     # 5.8 GB
```

`huggingface-cli download` takes the same arguments.

**3. Supervised fine-tuning.** The 0.5B and 1.5B models train on two GPUs, the 3B model on four.

```bash
CUDA_VISIBLE_DEVICES=0,1 llamafactory-cli train configs/llamafactory/sft_qwen2.5-1.5b.yaml
python scripts/check_checkpoint.py checkpoints/sft/qwen2.5-1.5b --fix
```

The second command checks the checkpoint and sets its end-of-sequence tokens. Without it, generation does not
stop at the end of an answer. The other models use `sft_qwen2.5-0.5b.yaml` and `sft_qwen2.5-3b.yaml`, and the
3B model needs `CUDA_VISIBLE_DEVICES=0,1,2,3`.

**4. GRPO with a feedback weight.** Run the command once per weight, each time with its own output folder.

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 --master_port 29500 \
  scripts/grpo_feedback.py --config configs/grpo/qwen2.5-1.5b.yaml \
  --feedback_estimator weighted_grpo --feedback_weight 0.25 --seed 1 \
  --output_dir runs/grpo/qwen2.5-1.5b/a0.25
```

The folder name is `a<weight>`, written as in `a1.0`, `a0.75` and `a0.0`. The evaluation checks it against the
settings of the run. For the 3B model, use `CUDA_VISIBLE_DEVICES=0,1,2,3`, `--nproc_per_node 4` and
`configs/grpo/qwen2.5-3b.yaml`. Start the run with `torchrun`: the vLLM engine that TRL starts inside the
training process reads environment variables that `torchrun` sets.

`--feedback_estimator raw --loss_type dr_grpo` trains with the unnormalized estimator of the finite simulation
instead. The reported runs do not use it.

**5. Evaluation.** Give the script the models to test.

```bash
bash scripts/run_eval.sh checkpoints/sft/qwen2.5-1.5b      # the SFT model
bash scripts/run_eval.sh runs/grpo/qwen2.5-1.5b            # every finished GRPO run of the model
```

Each model answers MATH-500 with 16 responses per problem and GSM8K with one. The responses go to
`results/banks/` and the scores to `results/scores/`. Finished response files are kept, so the same command
samples only what is missing. `GPUS="0 1 2 3"` in front of the command uses four GPUs. The statistics then
follow as shown above.

## Acknowledgements

The project builds on [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) for supervised fine-tuning,
[open-r1](https://github.com/huggingface/open-r1) and [TRL](https://github.com/huggingface/trl) for GRPO,
[vLLM](https://github.com/vllm-project/vllm) for sampling and
[Math-Verify](https://github.com/huggingface/Math-Verify) for answer checking.

`third_party/` holds LLaMA-Factory and open-r1 under their own Apache-2.0 licenses, with two additions: the
`openr1_math_5k` dataset entry in LLaMA-Factory's `data/dataset_info.json`, and the `math_accuracy` reward in
open-r1's `src/open_r1/rewards.py`.

The data come from [OpenR1-Math-220k](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k),
MATH (Hendrycks et al., 2021), [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)
(Lightman et al., 2024) and [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (Cobbe et al., 2021). The
models are [Qwen2.5](https://arxiv.org/abs/2412.15115) base models. Qwen2.5-0.5B and 1.5B are released under
Apache-2.0, and Qwen2.5-3B under the Qwen Research License.

The closest related work is Zhu et al., "The Surprising Effectiveness of Negative Reinforcement in LLM
Reasoning" (NeurIPS 2025, [arXiv:2506.01347](https://arxiv.org/abs/2506.01347)).
