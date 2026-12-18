# Learning from correct and incorrect responses

This project studies how the weighting of correct and incorrect responses affects
policy-gradient estimates and learning in RLVR for mathematical reasoning. It has two parts
that share one environment:

1. **Finite simulation** (`src/`, `run_finite.py`, `notebooks/`): exact gradients, sampling
   variance and learning trajectories for synthetic categorical policies.
2. **LLM experiments** (`llm/`, `scripts/`): cold-start SFT with LLaMA-Factory, GRPO with
   feedback weighting on open-r1/TRL, and Pass@k plus token-budget evaluation with vLLM.
   This follows the project proposal and the midterm report.

For raw feedback, we use `r - (1 - weight)` and average over all generated responses.
Weights 1, 0, and 0.5 give positive-only, negative-only, and equal-mixture updates.
With on-policy sampling and full-response scores, these estimates have the same mean.
Their covariance can differ.

## Repository layout

| Path | Contents |
|---|---|
| `src/`, `run_finite.py`, `configs/raw-finite.json`, `notebooks/`, `tools/` | finite simulation (unchanged) |
| `llm/` | LLM-stage library: answer checker, data preparation, feedback weighting, bank metrics |
| `scripts/` | command-line entry points (data, checkpoint check, GRPO, sampling, analysis, the evaluation runner, setup) |
| `configs/llm/`, `configs/llamafactory/`, `configs/grpo/`, `configs/deepspeed/` | data, SFT, GRPO and DeepSpeed configurations |
| `model/` | the three base models, downloaded with `hf download` (not part of the repository) |
| `data/` | the four prepared data files in `sft/`, `grpo/`, `eval/` (raw downloads are deleted after the build) |
| `third_party/` | LLaMA-Factory `v0.9.4` and open-r1 `5b6ff22` (its final commit). Two additions: the `openr1_math_5k` dataset entry in LLaMA-Factory's `data/dataset_info.json`, and the project's `math_accuracy` reward in open-r1's `src/open_r1/rewards.py` (Part 2, step 3). Otherwise unmodified. |
| `tests/` | unit tests for both parts |

## Environment (one for everything)

Use Python 3.11. All third-party versions are pinned in `requirements.txt`, and the two
frameworks are installed from `third_party/` without re-resolving dependencies:

```bash
bash scripts/setup_env.sh                    # creates .venv; safe to re-run
WITH_FLASH_ATTN=1 bash scripts/setup_env.sh  # Linux only: also build flash-attn (optional)
source .venv/bin/activate                    # Windows Git Bash: source .venv/Scripts/activate
```

**Linux GPU server.** You get torch 2.6.0 with CUDA 12.4, vLLM 0.8.5 and DeepSpeed 0.16.8. This
needs an NVIDIA driver that supports CUDA 12.4. Run SFT, GRPO and evaluation here.

**Windows or macOS.** You get CPU torch, with no vLLM or DeepSpeed. That is enough for data preparation, the
unit tests and the CPU smoke tests.

**Why these versions.**
- The pins follow open-r1 (torch 2.6.0, transformers 4.52.3, trl 0.18.0, accelerate 1.4.0, math-verify 0.5.2).
- `scripts/grpo_feedback.py` overrides one method of TRL 0.18.0 and refuses to run on another version.
- LLaMA-Factory `v0.9.4` is the newest release whose ranges include these pins. Newer releases need transformers ≥ 4.55.

**Slow Hugging Face access.** Set `HF_ENDPOINT=https://hf-mirror.com`.

**Checks**, run from the repository root:

```bash
python -m unittest discover -s tests -v   # all unit tests (CPU, offline once data/ exists)
python scripts/smoke_test_grpo.py         # real TRL/open-r1 code on a tiny model, CPU, ~1 min
python scripts/smoke_test_sft.py          # real LLaMA-Factory reads data/sft through its registry, CPU
```

## Part 1: finite simulation

```bash
python run_finite.py --config configs/raw-finite.json --out results/raw-001
```

Edit the configuration to change probabilities, labels, mixture weights, group sizes,
learning rate, or seeds. Keep probabilities positive and summing to one. Use small group
sizes for exhaustive enumeration; the default maximum is eight. The plotted
success-probability sweep assumes labels `[1,0,0]` and three responses.

For the notebook, run `jupyter lab notebooks/01_raw_feedback.ipynb` after
`pip install -r requirements-notebooks.txt`. To run it without Jupyter:

```bash
python tools/run_notebook.py notebooks/01_raw_feedback.ipynb --output results/01_raw_feedback_executed.ipynb
```

The notebook's `run_name` selects its output directory, so use a fresh name for each run. The
lightweight runner supports plain-Python cells and captures text outputs only.

Each run writes these files:
- `settings.json`: complete settings.
- `moments.csv`: means, covariance traces, enumeration errors and gradient checks.
- `summary.json`: numerical checks, optimal mixture weights and environment versions.
- `arrays.npz`: exact means and covariances, and every toy learning trajectory. Load it with
  `numpy.load(path, allow_pickle=False)`.
- `variance_and_learning.png`.

Learning bands are 10th–90th percentiles over toy seeds, not confidence intervals.

## Part 2: LLM experiments

**Models** (changed on 2026-11-23 from the proposal's three trained models, for compute):
- **Qwen2.5-1.5B is the core model**: SFT and all five GRPO runs, compared with the Qwen2.5-Math-1.5B
  baseline below. Its SFT bank is the starting point of every comparison; its original base model
  is not tested (decided 2026-11-25).
- **Scale-up: Qwen2.5-0.5B, 1.5B and 3B.** They differ only in size and get the same SFT. 0.5B and
  3B then get GRPO only with the feedback weight that did best on 1.5B: **α = 0.25** (decided
  2026-11-25), with no other α as a control. 0.5B trains on 2 × 4090, 3B on 4 × 4090.
  - **How α was chosen.** The step-two rule of `llm/hypotheses.py` was applied to 1.5B's MATH-500
    scores: the smallest largest shortfall from the best mode over Pass@1/5/10 (no budget) wins.
    The shortfalls were 0.4 points for α = 0.25, 1.3 for 0.5, 3.5 for 0.75 and 3.9 for 1.0; α = 0
    collapsed. The mean of Pass@1/5/10 gives the same order (0.650 vs 0.646 for α = 0.5).
  - **Caveat.** There is no validation set, so the weight was chosen on 1.5B's test scores and then
    transferred to 0.5B and 3B. The report says so.
- **Qwen2.5-Math-1.5B is a test-only baseline.** It is already trained for math, so it gets no SFT
  and no RL. It is tested once, zero-shot, with the same prompt and decoding as the other models,
  into the `base` banks: `results/banks/qwen2.5-math-1.5b/{math500,gsm8k}/base`. It also gets the
  harness check (step 4).

Every step uses one fixed system prompt and the same length limits: prompt ≤ 1,024 tokens and
response cap L = 3,072. Together these fill Qwen2.5-Math-1.5B's 4,096-token context. The system
prompt (`configs/llm/data.json`) asks for a boxed answer in open-r1's response format; its second
sentence is open-r1's own format instruction:

```text
Please reason step by step, and put your final answer within \boxed{}. Respond in the following format: <think>
...
</think>
<answer>
...
</answer>
```

**Download the models** into `model/`, from the repository root. The revisions are pinned, so
every machine trains from the same weights.

```bash
export HF_ENDPOINT=https://hf-mirror.com   # optional: mirror for servers in mainland China
hf download Qwen/Qwen2.5-Math-1.5B --revision 4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2 --local-dir model/Qwen2.5-Math-1.5B  # 2.9 GB
hf download Qwen/Qwen2.5-0.5B      --revision 060db6499f32faf8b98477b0a26969ef7d8b9987 --local-dir model/Qwen2.5-0.5B       # 1.0 GB
hf download Qwen/Qwen2.5-1.5B      --revision 8faed761d45a263340a0528343f099c05c9a4323 --local-dir model/Qwen2.5-1.5B       # 2.9 GB
hf download Qwen/Qwen2.5-3B        --revision 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b --local-dir model/Qwen2.5-3B         # 5.8 GB
```

`huggingface-cli download` takes the same arguments. Qwen2.5-3B is under the Qwen Research
License (research use); the other models are Apache-2.0.

**How the parts connect.**
- **Training is run by hand** from the YAMLs: SFT from `configs/llamafactory/sft_<model>.yaml`
  (step 2), and GRPO from `configs/grpo/<model>.yaml` (step 3).
  - **Five GRPO runs per model**, one per feedback weight α ∈ {1.0, 0.75, 0.5, 0.25, 0.0}, all with
    training seed 1, for Qwen2.5-1.5B. Qwen2.5-0.5B and 3B get only the weight that did best on 1.5B (`a0.25`).
  - Every run gets its own folder, `--output_dir runs/grpo/<model>/a<α>` (`a<α>-s<seed>` for a seed other than 1),
    written as in `a0.75` and `a1.0`.
  - `grpo_feedback.py` resumes from the last checkpoint in its output folder, so two runs must
    never share one; the YAMLs' `default` is only a placeholder.
- **The evaluation** (step 4) is `bash scripts/run_eval.sh <model path>`, given the SFT checkpoint
  or the GRPO runs once they have finished. It tests them and writes the scores under `results/`.
- **Statistics, figures and tables come afterwards** and read only `results/scores`.

### 1. Data (`data/`)

```bash
python scripts/prepare_data.py    # download to data/raw (~2.2 GB), build, then delete data/raw
```

`--keep-raw` keeps the downloads, `--stage download|build` runs one step, and `--overwrite`
replaces existing files. The dataset revisions are pinned in `configs/llm/data.json`, so the
build is reproducible.

The four datasets of the proposal, one role each. There is no validation set.

| File | Dataset | Role |
|---|---|---|
| `data/sft/openr1_math_5k.json` | OpenR1-Math-220k, default split | SFT: 5,000 R1 traces |
| `data/grpo/train.jsonl` | MATH train split (7,500 problems) | GRPO training: 2,000 problems, stratified by level (10/20/30/25/15 %) |
| `data/eval/math500.jsonl` | MATH-500 | test, used only for the final evaluation |
| `data/eval/gsm8k_test.jsonl` | GSM8K test | transfer check, one response per problem |

The MATH train split is downloaded from `SevenAIGmbH/MATH-lighteval`, a mirror of Hendrycks et
al.'s MATH. The original `hendrycks/competition_math` is no longer available.

**Formats.**
- **SFT** uses the LLaMA-Factory alpaca format: `{"instruction": problem, "input": "", "output": R1 trace}`.
  - The trace is in open-r1's format, `<think>\n{reasoning}\n</think>\n<answer>\n{solution}\n</answer>`.
    The solution is the text the R1 trace has after `</think>`, and it ends with the boxed answer.
  - It is registered as `openr1_math_5k` in `third_party/LLaMA-Factory/data/dataset_info.json`.
    That entry's `file_name` points back to `data/sft/`.
  - The fixed system prompt comes from `default_system` in the SFT YAMLs.
- **GRPO and the test sets** use `{"prompt": [system, user], "solution": gold final answer}`.
  - Training uses only `prompt`. The reward compares the final `\boxed{}` answer with `solution`.
  - A problem's id is its line number.

The SFT traces satisfy all of the following:
- They are correct and complete.
- They have exactly one `<think>` block, with non-empty reasoning, followed by a non-empty
  solution. They contain no `<answer>` tags of their own.
- After rewriting into open-r1's format, the response is ≤ 3,072 tokens, and each problem keeps
  its shortest qualifying trace. All 5,000 pass open-r1's `format_reward`.
- They were re-checked with the same answer checker the reward uses.
- Problems sharing any 8-gram (or an exact match) with MATH train/test or the GSM8K test set
  were removed.

**Build record.** `prepare_data.py` prints these counts; no record files are kept.
- **OpenR1.**
  - 93,733 rows → 17,591 problems with a qualifying trace.
  - 2,058 removed by decontamination: 2,017 by 8-gram, 41 exact. By the set they matched:
    MATH train 1,509, MATH test 542, GSM8K test 7.
  - 15,533 remain → 5,000 sampled.
  - Response length: median 2,102 tokens, maximum 3,072. 84 % of the traces come from olympiads.
  - This set was rebuilt on 2026-11-20 for the open-r1 format. The pool shrank, so the random
    sample changed: 1,652 problems are shared with the earlier set, and their traces are
    identical apart from the format.
- **MATH train.** 7,500 → 7,488 usable → 2,000 sampled (levels 200/400/600/500/300). The 2,000
  problems, MATH-500 and GSM8K are unchanged by the format rebuild; only the system turn of each
  `prompt` changed.
- **MATH-500.** All 500 gold answers parse, and all 500 reference solutions score 1 under the checker.

### 2. Cold-start SFT (LLaMA-Factory)

SFT is full-parameter. 0.5B and 1.5B train on two GPUs; 3B trains on four (the server upgraded to
4 × 4090, 2026-11-25). The models run one after another.

```bash
for m in qwen2.5-0.5b qwen2.5-1.5b; do
  CUDA_VISIBLE_DEVICES=0,1 llamafactory-cli train configs/llamafactory/sft_$m.yaml
  python scripts/check_checkpoint.py checkpoints/sft/$m --fix
done
CUDA_VISIBLE_DEVICES=0,1,2,3 llamafactory-cli train configs/llamafactory/sft_qwen2.5-3b.yaml
python scripts/check_checkpoint.py checkpoints/sft/qwen2.5-3b --fix
```

`checkpoints/sft/<model>` holds the full weights. It is the SFT baseline that every RL run of
that model starts from; there is no merge step.

- **Training settings.** LLaMA-Factory launches torchrun over every visible GPU. Per update: 16
  sequences (1 per GPU × 8 accumulation steps × 2 GPUs; for 3B, 1 × 4 × 4 GPUs). Learning rate 1e-5,
  2 epochs. These are pilot starting values.
  - There is no eval split, since the project has no validation set. All 5,000 traces are trained on.
  - That gives about 312 updates per epoch and 624 in total.
- **Memory.** Full fine-tuning keeps fp32 master weights and Adam states, about 16 bytes per
  parameter, so it needs DeepSpeed ZeRO-3 to split them over the GPUs.
  - All three models use LLaMA-Factory's own `examples/deepspeed/ds_z3_config.json`. On four GPUs,
    3B needs about 12.4 GB per GPU before activations, the same as 1.5B on two.
  - **Fallback for 3B.** On two GPUs 3B would need about 25 GB per GPU, and it may also run out of
    memory on four. In either case, set `deepspeed: configs/deepspeed/ds_z3_offload.json` in its
    YAML (and 8 accumulation steps on two GPUs).
    - That config moves the optimizer state (about 37 GB) to CPU RAM, so the server needs about
      64 GB of RAM.
    - It is LLaMA-Factory's `ds_z3_offload_config.json` with two changes: the weights stay on the
      GPUs, and `zero_force_ds_cpu_optimizer` is false. The Trainer's PyTorch AdamW then runs on the
      CPU without compiling DeepSpeed's CPU Adam.
- **Dataset and prompt.** The training YAMLs read the dataset through LLaMA-Factory's registry
  (`dataset_dir: third_party/LLaMA-Factory/data`). They set `default_system` to the shared
  system prompt, so SFT sees exactly the prompt that GRPO and evaluation use.
- **Retrain after the format change.** The SFT data and the system prompt changed on 2026-11-20
  (open-r1's `<think>`/`<answer>` format). A checkpoint trained before that date must be trained
  again.

`check_checkpoint.py` confirms three things:
- The saved chat template reproduces the training format.
- The context length is enough.
- Sampled answers stop.

It also reports the share of finished sampled answers in open-r1's format, as a warning only.

With `--fix` it also sets the end-of-sequence tokens to `<|im_end|>` and `<|endoftext|>`. The base
models stop only at `<|endoftext|>`, so without this vLLM and TRL would treat every answer as
truncated.

### 3. GRPO with feedback weighting (open-r1 + TRL 0.18)

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 --master_port 29500 \
  scripts/grpo_feedback.py --config configs/grpo/qwen2.5-1.5b.yaml \
  --feedback_estimator weighted_grpo --feedback_weight 1.0 --seed 1 \
  --output_dir runs/grpo/qwen2.5-1.5b/a1.0
```

Launch with `torchrun`, not `accelerate launch --num_processes 1`. TRL's colocated vLLM
(`external_launcher`) reads `RANK`, `LOCAL_RANK`, `MASTER_ADDR` and `MASTER_PORT`, and for a single
process only torchrun sets them (otherwise `KeyError: 'RANK'`). Two runs at the same time would need
different `--master_port`s.

Optional SwanLab logging: `uv pip install --python .venv/bin/python "swanlab>=0.9.0" -c requirements.txt`, `swanlab login`,
`export SWANLAB_PROJ_NAME=<project>` (not `SWANLAB_PROJECT`, which SDK 0.9+ parses as JSON), then add `--report_to swanlab --run_name <name>`. SwanLab cloud refuses SDKs
below 0.9 (HTTP 422), and transformers 4.52's own SwanLab callback breaks on 0.9+, so the script uses SwanLab's callback.

Run it once for each of the five weights (`--feedback_weight` 1.0, 0.75, 0.5, 0.25, 0.0), each with
its own `--output_dir` (`a<α>`, see the top of Part 2). The configs set `seed: 1`.
More training seeds would only add runs (`-s2`, `-s3`); the evaluation and the decision rules take
any number of seeds, as long as every mode has the same ones.

RL trains a LoRA adapter (r = 64) on top of the full SFT checkpoint. There is one config per model:
`configs/grpo/qwen2.5-0.5b.yaml`, `qwen2.5-1.5b.yaml` and `qwen2.5-3b.yaml` (`qwen2.5-math-1.5b.yaml` is no longer used).

Every config makes 128 completions per update (16 problems × 8): micro-batch 1 × 64 accumulation × 2 GPUs
(3B: 1 × 32 × 4 GPUs, launched with `CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node 4`).
Larger micro-batches ran out of memory on a 24 GB 4090 next to vLLM: the fp32 logit gradient of 2 × 3072 tokens
over the 151,936-token vocabulary alone is 3.5 GiB. `completions_per_step: 128` makes the script refuse a launch
with another total; on one GPU pass `--gradient_accumulation_steps 128`. The script also sets
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

**vLLM memory share.** `vllm_gpu_memory_utilization` is not vLLM's share alone. vLLM 0.8.5 takes
total memory × share and subtracts every live torch tensor of the process, so the share must cover
the training copy of the model, vLLM's own weights and the KV cache.
- 0.5B and 1.5B use 0.35 with one vLLM copy per GPU.
- 3B at 0.4 with one copy per GPU stopped at start-up (2026-11-26): 11.5 GiB of weights against a
  9.6 GiB budget gives "No available memory for the cache blocks".
- The 3B config therefore sets `vllm_tensor_parallel_size: 2` and a share of 0.5. TRL 0.18's
  colocated vLLM then splits each copy over the GPU pairs [0,1] and [2,3], which leaves 2.9 GiB of
  vLLM weights per GPU. These are untested starting values.
- Watch the vLLM line `GPU KV cache size` at start-up and `nvidia-smi` in the first steps. Lower the
  share if training runs out of memory; raise it if vLLM reports no KV cache memory.

Run one job at a time on all GPUs (decided 2026-11-24). Within a seed,
every setting sees the same problem order.

| `--feedback_estimator` | Advantage | Loss |
|---|---|---|
| `weighted_grpo` (proposal, main comparison) | `2[α r + (1−α)(1−r)] · Â + β Φ`; α = 1 positive-only, 0 negative-only, 0.5 plain GRPO | `--loss_type grpo` |
| `raw` (course document, midterm control) | `r − (1 − λ) + β Φ`; no mean or std on the r part, so uniform groups still contribute | `--loss_type dr_grpo` |

**Rewards.** Each completion gets two rewards, both from open-r1's registry
(`open_r1.rewards.get_reward_funcs`):
- **`math_accuracy`** (r): added to open-r1's `rewards.py` by this project.
  - r = 1 when the completion stopped on its own and its final `\boxed{}` answer after
    `</think>` is mathematically equivalent to the gold answer (math-verify, through
    `llm/math_answer.py`).
  - When that comparison fails, a trailing percent sign is dropped from both answers and they
    are compared again, as Qwen's evaluation scripts do. So `25\%` matches 25; math-verify alone
    reads `25\%` as 0.25.
  - r = 0 when the answer is wrong, missing, unparseable, or truncated at L.
  - A completion has stopped when it ends on `<|im_end|>` or `<|endoftext|>`, the rule
    evaluation uses.
- **`format`** (f): open-r1's own `format_reward`, unchanged. f = 1 when the completion matches
  `<think>\n...\n</think>\n<answer>\n...\n</answer>`.

**Feedback weighting.** It lives in the advantages, not in a reward. TRL standardises the reward
sum within each group, so rewards r, r − 1 and r − (1 − λ) all give the same advantages.
`FeedbackGRPOTrainer` therefore replaces TRL's advantages after TRL computes them.
- `Â` is TRL's group-normalised advantage of r alone. The script fixes TRL's `reward_weights` to [1, 0].
- The polarity weight multiplies the r part only.

**Format term.** β Φ is the same in every run, so runs differ only in the weighting. β is
`format_weight`, 0.1 in every config.
- **What Φ is.** f minus its mean over the group's finished completions.
- **Truncated completions get Φ = 0.** Their r is already 0. Scoring them as bad format would
  reward stopping itself, which shortens responses and confounds the budget comparison (H2).
- **Centred, not divided by the group std**, so β stays a small bonus. Standardising would make the
  push largest exactly when almost every completion is well formatted.
- **β = 0** gives exactly the feedback weighting alone.
- **No dependence on α or λ.** So the raw estimator keeps one expected update for every λ.

**Metrics to watch in a pilot.**
- `rewards/format_reward/mean`: format rate over all completions.
- `feedback/format_finished`: format rate over finished completions.
- `feedback/format_mass`: mean |β Φ|.
- `feedback/endoftext_stop`: share of completions that stopped on `<|endoftext|>`. TRL's loss mask
  runs into the padding for these, so look into it if the share is not ≈ 0.
- `completions/clipped_ratio`.

**Decision rules, fixed before the main runs.**
- **Truncation.** If the SFT baseline truncates more than 10 % of its responses on training
  prompts (`completions/clipped_ratio`), raise the cap L in every mode. The Qwen2.5-Math-1.5B baseline cannot
  go higher because of its 4K context, so it would then be tested at a different cap. A soft overlong penalty (DAPO) is the last resort; it
  would be the same in every mode and reported as a deviation. Masking truncated samples is not
  used, because it biases the raw estimator.
- **No length penalty otherwise.** Response length is an outcome for H2, and truncation already
  scores r = 0.
- **Format weight.** If `feedback/format_finished` falls below 95 %, raise `format_weight`
  (for example to 0.2–0.5) before the main runs, for every model and mode. It stays 0.1
  otherwise. DeepSeek-R1-Zero and open-r1 weight format 1:1, but they teach the format from
  scratch; here SFT already teaches it.

The script refuses inconsistent settings:
- the wrong loss type for the estimator;
- `beta ≠ 0`;
- `num_iterations ≠ 1`;
- `reward_weights` set by hand, or `format_weight < 0`;
- caps that differ from `configs/llm/data.json`.

Every step it also checks two things: the rewards it recorded are TRL's own (same values, same
order), and they reproduce TRL's advantages.

### 4. Evaluation: Pass@k and fixed token budgets

The protocol and the decision rules below are fixed before the test sets are read; MATH-500 and
GSM8K are evaluated once.

**What is measured.** Every MATH-500 bank holds 16 responses per problem, from an original base
model (zero-shot), the SFT baseline or the final adapter of one RL run. For each bank and each budget, the scores give Pass@1, Pass@5
and Pass@10, averaged over problems. Pass@k within budget B is the chance that a verified answer
arrives within the first k attempts and B generated tokens.

| Budget | Pass@1 | Pass@5 | Pass@10 |
|---|---|---|---|
| none (`no_budget.csv`) | one attempt is correct (sharpness) | at least one of 5 attempts (coverage) | at least one of 10 attempts (coverage) |
| 1L, 4L, 8L (`budget_1L.csv`, …; L = 3,072) | the same, as one attempt always fits | the same attempts, but they must also fit in B | the same attempts, but they must also fit in B |

- **No budget.** This is the unbiased estimator 1 − C(16−c, k)/C(16, k), where c is the number of
  correct responses.
- **Budget rule** (midterm):
  - responses are consumed in order;
  - each costs its generated tokens (prompt excluded, end token included), and an unfinished one
    costs L;
  - an attempt that does not fit in the remaining budget is cut there, charged the remainder, and
    counts as a failure;
  - a problem is solved only when a complete, verified response fits.
- **Every order.** The 16 responses are independent draws, so every order is an equally valid
  sequence of attempts. `budgeted_pass_at_k` averages the rule over all orders in closed form,
  which removes about a point of order noise.
  - For k ≤ 16 the result is unbiased. With an unlimited budget it equals the unbiased Pass@k.
  - Pass@1 is the same under every budget, because a single attempt costs at most L.
- **Which budgets.** 4L is the proposal's budget ("within four times the response cap") and decides
  H2 through Pass@10. 1L and 8L bracket it, as in the midterm's budget figure.
- **GSM8K** gets one response per problem and reports Pass@1 with no budget only (the transfer
  check).

**Checks, not results** (`checks.csv`):
- `capped_rate` (truncation), `unparsed_rate` and `mean_tokens`;
- `format_rate`, the share of finished responses in open-r1's format (H3 reports it per model);
- `stop_token_rate`, which should be 1;
- `same_text_as_sft`: with shared seeds, an adapter that was not applied reproduces the SFT
  baseline's texts, and `score_banks.py` warns.

**Decision rules** (`llm/hypotheses.py`).
- **Scope.** They compare the weighted_grpo modes α ∈ {1, 0.75, 0.5, 0.25, 0}. All modes must have
  the same training seeds, and gaps pair runs by seed. Raw-estimator control runs, if trained, go
  in `runs/grpo/<model>/raw-a<λ>`; `run_eval.sh` tests them like the others, and they stay
  outside these decisions.
- **Strong and best.** A gap is *strong* when its mean is at least 3 points and it is positive in
  every seed; with the one training seed of the plan, that is the gap of the single pair of runs. A
  mode is *best* when no other mode is 3 points or more ahead of it.
- **H1** holds in a model when reward-only (α = 1) is strong and best on Pass@1, and penalty-only
  (α = 0) is strong and best on Pass@10. H1 is supported in at least two models, H3 in all three.
- **H2** is supported when H1 holds and, in at least two of those models, the gap in Pass@10
  within 4L (penalty-only minus reward-only) is strong. Otherwise the coverage gain is a sampling-cost
  trade-off.
- **Step two.** A mixture that is within 2 points of the best mode on Pass@1, Pass@5 and Pass@10
  at once, in at least two models, is the balanced winner. This binds only if H1 holds. Without a
  winner, the shortfalls give the price of the trade-off.

**Sampling.**
- **Decoding.** Temperature 0.6, top-p 0.95 and cap L = 3,072, the same for every model and mode
  (`configs/llm/data.json`). This is the evaluation setting of Zhu et al.; training still samples
  at temperature 1.0. `generate_bank.py --final-test` refuses other values.
- **One request per sample.** Each (problem i, sample j) is its own vLLM request with seed
  `seed·10^7 + 1000·i + j`, stored in the record.
  - Samples are independent within and across problems, and banks with different `--seed` share
    no random stream.
  - The first 10 samples of a 16-sample bank are the 10-sample bank (the proposal's fallback).
  - The reason: for `n=16, seed=S`, vLLM 0.8.5 (V1 engine) seeds the samples S…S+15 for every
    problem, so banks made with seeds 0 and 1 shared 15 of their 16 streams.
- **Finished responses.** A response has finished when it stopped on its own, on a stop token (the
  GRPO reward's rule). A response cut at L is unfinished and scores 0.
- **Seeds** (`--seed`), one per model and data set. The SFT baseline and the RL runs of a model
  share random numbers, which sharpens their paired comparison. The models share none, so they
  stay independent replications.

  | Model | MATH-500: base, SFT and every RL bank | GSM8K: base, SFT and every RL bank |
  |---|---|---|
  | Qwen2.5-Math-1.5B (test-only baseline) | 10 | 11 |
  | Qwen2.5-0.5B | 40 | 41 |
  | Qwen2.5-1.5B | 20 | 21 |
  | Qwen2.5-3B | 30 | 31 |

**Running it.** Give `run_eval.sh` the models to test, from the repository root on the GPU server:

```bash
bash scripts/run_eval.sh checkpoints/sft/qwen2.5-1.5b                   # the SFT model
bash scripts/run_eval.sh runs/grpo/qwen2.5-1.5b                         # every finished GRPO run of the model
bash scripts/run_eval.sh runs/grpo/qwen2.5-1.5b/a1.0                     # one run
bash scripts/run_eval.sh model/Qwen2.5-Math-1.5B                        # test-only baseline: zero-shot base banks + harness check
```

- **What it does.** Each model answers MATH-500 (16 responses per problem) and GSM8K (one
  response), with the seeds above. Then every bank of that model, the earlier ones included, is
  scored (`score_banks.py`) and the tables are printed.
- **GPUs.** Several paths can be given at once. The banks are shared out over `GPUS` (default
  `"0 1"`), one bank per GPU at a time. On the four-GPU server:
  `GPUS="0 1 2 3" bash scripts/run_eval.sh checkpoints/sft/qwen2.5-3b runs/grpo/qwen2.5-3b`.
- **Run checks.** A GRPO run is tested only once training has finished, which is when
  `grpo_feedback.py` writes its `feedback.json`. That file must match the folder name (estimator,
  weight, seed) and the base model `checkpoints/sft/<model>`. Given a folder of runs, the script
  skips the unfinished ones.
- **Reruns.** Finished banks are kept, so the same command samples only what is missing. A bank
  that failed leaves only its log. The scores are rebuilt from all finished banks each time. The
  runs take hours, so start them inside `tmux` or with `nohup`.
- **Base models.** Given an original base model (`model/Qwen2.5-Math-1.5B`), the script tests it
  like the SFT model, zero-shot with the same prompt, decoding and seeds, into the `base` banks, and
  also runs the harness check below. The trained models' own base models (Qwen2.5-0.5B/1.5B/3B)
  are not tested: their SFT bank is the starting point (decided 2026-11-25).
  - A base model has not learned the `<think>`/`<answer>` format, so expect a low `format_rate` and
    more truncation. The checker still reads its last `\boxed{}` (the whole response, when there is
    no `</think>`), but a response cut at L scores 0, so the base banks measure the model under the
    project's prompt rather than its best possible score. The harness check is the published-score
    anchor.
- **Harness check.** The script runs the base model on GSM8K and compares it with the published
  score. The check passes within 3 points and is written to `results/harness/<model>/check.json`.
  - The prompt is a K-shot plain-text one (`Question: …\nAnswer: …`) with Wei et al.'s exemplars
    from Qwen2.5-Math's `evaluation/examples.py`. Their final sentence is boxed, so that the shared
    checker applies.
  - Decoding is greedy, with 2,048 tokens, stopping at the next question.
  - If it fails, look at `unparsed` and `truncation` in `results/harness/<model>.log` first. A
    response cut at 2,048 tokens scores 0 here, whereas Qwen's harness still parses it.

  | Base model | Shots | Published GSM8K |
  |---|---|---|
  | Qwen2.5-Math-1.5B | 8 | 76.8 (Qwen2.5-Math report, Table 2) |
  | Qwen2.5-0.5B | 4 | 41.6 (Qwen2.5 blog) |
  | Qwen2.5-1.5B | 4 | 68.5 (Qwen2.5 blog) |
  | Qwen2.5-3B | 4 | 79.1 (Qwen2.5 blog) |

**Results** (`results/`):

| Folder | Contents |
|---|---|
| `scores/<model>/math500/` | `no_budget.csv`, `budget_1L.csv`, `budget_4L.csv`, `budget_8L.csv`: Pass@1, Pass@5 and Pass@10, one row per bank (`sft`, `base`, or `a0.5@s2` for α 0.5, seed 2); `checks.csv`; `per_problem.csv` (every number per problem) |
| `scores/<model>/gsm8k/` | `no_budget.csv` (Pass@1), `checks.csv`, `per_problem.csv` |
| `banks/<model>/math500/`, `banks/<model>/gsm8k/` | one folder per SFT model or run: `bank.jsonl` (every response) and `settings.json`, with its log beside it |
| `harness/<model>/` | the base model's GSM8K bank and `check.json` (optional) |

`score_banks.py` scores every finished bank in one folder
(`python scripts/score_banks.py results/banks/<model>/math500 --out results/scores/<model>/math500`).
It refuses the following inputs:
- banks that differ in data file or decoding, for example `N=10` next to 16 responses;
- records without a sample seed (banks made before the seed rule);
- an `--out` folder that holds other files than its own.

**Afterwards: statistics, figures and tables.** `analyze_banks.py` reads `results/scores` only, never
the banks, and works per model. The decision rules were written for three models with all five modes
each, and only Qwen2.5-1.5B has all five. They are therefore applied to that model alone (decision of
2026-11-29): its `decision.json` gives H1, H2 and step two, H3 is reported as not testable as
registered, and the SFT → α = 0.25 comparison at 0.5B, 1.5B and 3B stands in for it. `decide.py`, which
combines three models, is not used.

```bash
python scripts/analyze_banks.py --scores results/scores/qwen2.5-1.5b/math500 --before sft --modes a1.0 a0.75 a0.5 a0.25 a0.0 \
    --endpoints a1.0 a0.0 --compare sft a1.0 --compare sft a0.75 --compare sft a0.5 --compare sft a0.25 \
    --compare a1.0 a0.75 --compare a1.0 a0.5 --compare a1.0 a0.25 --out results/analysis/qwen2.5-1.5b/math500
python scripts/analyze_banks.py --scores results/scores/qwen2.5-3b/math500 --before sft --compare sft a0.25 \
    --out results/analysis/qwen2.5-3b/math500        # the same for qwen2.5-0.5b and for every gsm8k folder
python scripts/bank_outcomes.py results/banks --out results/analysis/outcomes
python scripts/level_scores.py --out results/analysis/levels
python scripts/make_figures.py --out results/figures
python scripts/make_report.py --out <report folder> --results results/results.csv
```

- **`analyze_banks.py` outputs:**
  - `conditions.csv`: per budget and condition, the mean and half-range of Pass@1/5/10 over the
    training seeds;
  - `bootstrap.json`: paired prompt bootstrap intervals, per seed and on seed means;
  - `transitions.json`: difficulty buckets (never, sometimes, usually) of the SFT bank, and
    per-problem transitions. The buckets come from the same bank as the "before", so part of the
    movement at the bucket edges is regression to the mean;
  - `decision.json`;
  - `pass_at_k_by_budget.png`.
- **Refusals.** `analyze_banks.py` refuses a decision with unequal training seeds across modes, or
  without Pass@5, Pass@10 and Pass@10 within 4L.
- **`bank_outcomes.py`** is the one script of this stage that reads the banks. `--out` must be new.
  - `outcomes.csv`: per bank, the shares of responses that are correct, finished but wrong, cut at
    the cap, and cut in a repetition loop (the last 3,000 characters compress below 10%), with
    token lengths;
  - `per_problem.csv`: per problem, how many responses finished, were correct and looped;
  - `decomposition.csv`: the Pass@1 change from the SFT bank, split within each problem into
    finishing more often and being right more often when finished.
- **`level_scores.py`** splits the MATH-500 scores by the official difficulty level (1 to 5):
  `by_level.csv` has the mean Pass@k of every bank on each level. `data/eval` keeps no level, so
  the script takes it from the MATH-500 source file at the pinned revision, downloaded to a
  temporary folder unless `--raw data/raw` is given. GSM8K has no difficulty label and is not
  split. `--out` must be new.
- **`make_figures.py`** draws the presentation figures from the scores and the scores by level.
  It rewrites `results/figures/` on every run.
- **`make_report.py`** writes everything the final report takes from the results. It reads the scores and the
  analysis files above, never the banks.
  - `<report folder>/figures/*.pdf` and `<report folder>/tables/*.tex`, which the report's `main.tex` includes.
  - `results/results.csv`, the results file: one row per model, data set, condition and metric, with its 95 %
    bootstrap interval over problems.
  - `results/report_numbers.json`: the other numbers quoted in the text (paired differences, splits, counts).
  - The closed form of the expected update (Proposition 1 of the report) is checked by enumeration in
    `tests/test_llm_report.py`.
- **The registered hypotheses.** The proposal, the midterm report, `llm/hypotheses.py` and `decision.json` hold H1 and H2
  (reward-only best at Pass@1, penalty-only best at Pass@10, also within a token budget). Both fail on Qwen2.5-1.5B. The
  introduction of the report says what the proposal expected and that the experiments show a different picture.
- **Training curves** are not in the repository. The report's section on the penalty-only run rests on the
  evaluation banks and on the loss itself.

**The response cap in the results.** Every response is cut at L = 3,072 tokens, in training and in
evaluation, and "no budget" only means no budget over several attempts. The SFT models have 41–43% of
their MATH-500 responses cut, while RL treats a cut response as a failure and adapts. The SFT → RL
gains therefore include fitting the cap, and they were not re-measured without it.

**Compute.**
- A MATH-500 bank is about 8,000 responses × 2,000 tokens ≈ 16M generated tokens.
- A model has one SFT bank and one bank per run, so six MATH-500 banks; the three models come to
  about 0.3B generated tokens.
- If the first bank's time (printed when it is done) makes that too slow, use the proposal's
  fallback of 10 responses per problem: `N=10 bash scripts/run_eval.sh <model path>`, a prefix of
  the 16. Every bank of a model then needs the same N.

**Test-set rule.**
- There is no validation set, so extra weights beyond the three main settings are fixed in
  advance. They are never chosen on MATH-500.
- Files under `data/eval/` are read only with `--final-test`; pilots sample
  `data/grpo/train.jsonl`. The harness check reads GSM8K, but it involves no trained model and
  informs no training choice.
- Scores are printed as soon as a model is tested. They never feed back into training choices
  (weights, β, caps), which are fixed before the main runs.

## Conventions

- Every output directory must be new. Scripts refuse to overwrite earlier runs, so use a fresh
  name each time. The one exception is a `score_banks.py` folder, which holds only numbers
  computed from the banks and is rebuilt from them each time.
- `llm/math_answer.py` is the only answer checker. Data preparation, the GRPO reward and
  evaluation all call it.
- Large or local outputs are not meant for version control: `model/`, `checkpoints/`, `runs/`,
  `results/`, `.venv/` and `data/raw/` (if kept). If you make this a git repository, list them
  in `.git/info/exclude`.
- If you turn `third_party/` into submodules pinned at the commits above, re-apply the two
  additions:
  - the `openr1_math_5k` entry in LLaMA-Factory's `data/dataset_info.json`;
  - `get_math_accuracy_reward`, the `"math_accuracy"` registry entry and the `stop_token_ids`
    parameter of `get_reward_funcs` in open-r1's `src/open_r1/rewards.py`.

  `tests/test_llm_data_prep.py` and `tests/test_llm_rewards.py` catch a missing one.
