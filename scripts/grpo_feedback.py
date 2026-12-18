"""GRPO with feedback weighting, built on open-r1 (third_party/open-r1) and TRL 0.18.

Same flow as third_party/open-r1/src/open_r1/grpo.py, with three changes:
  * data: our prepared data/grpo/train.jsonl, whose `prompt` already holds the fixed system prompt
    and the problem (one source of truth shared with SFT and evaluation);
  * rewards: two functions from open-r1's registry (open_r1.rewards.get_reward_funcs):
      math_accuracy  r in {0,1}: the shared final-answer checker (llm/math_answer.py), registered there by
                     this project; a completion counts as finished when it ends on a stop token;
      format         f in {0,1}: open-r1's own format_reward, "<think>\\n...\\n</think>\\n<answer>\\n...\\n</answer>";
  * FeedbackGRPOTrainer replaces TRL's advantages after TRL computes them. A reward function cannot
    express the weighting, because TRL standardises the reward sum within each group:
      weighted_grpo  proposal: A = 2[alpha*r + (1-alpha)*(1-r)] * A_hat + beta*Phi   (requires loss_type=grpo)
      raw            course document / midterm: A = r - (1 - lambda) + beta*Phi     (requires loss_type=dr_grpo)
    A_hat is TRL's group-normalised advantage of r alone (the script fixes TRL's reward_weights to [1, 0]).
    Phi (llm.feedback_advantages.format_advantages) is f centred over the group's finished responses and 0
    for truncated ones. It is the same in every run, so runs differ only in the weighting. beta = --format_weight.

Run one job at a time on both GPUs from the repository root (torchrun, not accelerate launch), e.g.
  CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 --master_port 29500 \
      scripts/grpo_feedback.py --config configs/grpo/qwen2.5-1.5b.yaml \
      --feedback_estimator weighted_grpo --feedback_weight 1.0 --seed 1 --output_dir runs/grpo/qwen2.5-1.5b/a1.0
"""
import hashlib, json, logging, os, sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch: vLLM and training share one GPU; less fragmentation
sys.path.insert(0, str(ROOT))

import datasets, numpy as np, torch, transformers, trl
from transformers import set_seed
from transformers.trainer_utils import get_last_checkpoint
from trl import GRPOTrainer, ModelConfig, TrlParser, get_peft_config

from open_r1.configs import GRPOConfig, GRPOScriptArguments
from open_r1.rewards import get_reward_funcs
from open_r1.utils import get_model, get_tokenizer
from open_r1.utils.callbacks import get_callbacks

from llm.feedback_advantages import ESTIMATORS, apply_feedback, feedback_stats, format_advantages, group_advantages

logger = logging.getLogger(__name__)
TRL_VERSION = "0.18.0"  # FeedbackGRPOTrainer overrides a private method of this exact version
LOSS_TYPE = {"weighted_grpo": "grpo", "raw": "dr_grpo"}
REWARD_FUNCS = ("math_accuracy", "format")  # open-r1 registry names, in this order: r, then f
TRL_REWARD_WEIGHTS = [1.0, 0.0]  # TRL's own advantages come from r alone; the format term is added afterwards


@dataclass
class FeedbackArguments:
    train_file: str = field(default="data/grpo/train.jsonl", metadata={"help": "GRPO prompts from scripts/prepare_data.py"})
    data_config: str = field(default="configs/llm/data.json", metadata={"help": "data settings; their response cap must equal max_completion_length"})
    check_caps: bool = field(default=True, metadata={"help": "set false only for smoke tests with a short cap"})
    feedback_estimator: str = field(default="weighted_grpo", metadata={"help": "weighted_grpo (proposal, main comparison) or raw (control)"})
    feedback_weight: float = field(default=0.5, metadata={"help": "alpha (weighted_grpo) or lambda (raw): 1 positive-only, 0 negative-only"})
    format_weight: float = field(default=0.1, metadata={"help": "beta: weight of the format term, added after the feedback weighting, the same in every run"})
    completions_per_step: int = field(default=0, metadata={"help": "refuse a launch whose completions per update (micro-batch x GPUs x accumulation) differ; 0 = no check"})


class Recorded:
    """Wraps a reward function and keeps the values of its latest call (this process's completions, in
    TRL's order). FeedbackGRPOTrainer needs r and f separately; TRL only returns the advantages."""
    def __init__(self, func): self.func, self.__name__, self.last = func, func.__name__, None

    def __call__(self, **kwargs): self.last = self.func(**kwargs); return self.last


def stop_token_ids(tokenizer, model):
    """Ids that end a completion: the tokenizer's EOS and the generation config's, which vLLM stops on
    (after scripts/check_checkpoint.py --fix: <|im_end|> and <|endoftext|>, the stop ids of evaluation)."""
    g = model.generation_config.eos_token_id
    return sorted({tokenizer.eos_token_id, *([g] if isinstance(g, int) else g or [])})


def lockstep(generate, gen, seed, same):
    """Wraps vLLM's generate for tensor parallelism under torchrun (vllm_tensor_parallel_size > 1). The ranks of a
    pair share no state: both run the same prompts and must sample the same tokens, each from its own default CUDA
    generator `gen`. Training moves the two generators apart (LoRA dropout advances one by an amount that depends
    on the sequence lengths, and every rank trains on other completions). The pair then samples different tokens
    and, once it disagrees on which response has ended, hangs in NCCL (3B, step 3, 2026-11-26). So every generation
    starts from `seed()`, equal within a pair, and gives the generator back as it found it: generation does not
    change training's random numbers. `same(digest)` then says whether the whole pair sampled the same token ids."""
    def run(*args, **kwargs):
        state = gen.get_state(); gen.manual_seed(seed())
        try: outs = generate(*args, **kwargs)
        finally: gen.set_state(state)
        ids = [list(o.token_ids) for out in outs for o in out.outputs]
        if not same(hashlib.sha256(json.dumps(ids).encode()).hexdigest()):
            raise RuntimeError("the ranks of a vLLM tensor-parallel pair sampled different completions")
        return outs
    return run


class FeedbackGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, feedback_estimator, feedback_weight, format_weight, stop_token_ids, **kwargs):
        super().__init__(*args, **kwargs)
        if len(self.reward_funcs) != 2 or self.reward_weights.tolist() != TRL_REWARD_WEIGHTS:
            raise ValueError(f"needs the two rewards (r, f) and TRL reward_weights {TRL_REWARD_WEIGHTS}")
        self.reward_funcs = [Recorded(f) for f in self.reward_funcs]
        self.feedback_estimator, self.feedback_weight, self.format_weight = feedback_estimator, feedback_weight, format_weight
        self.stop_ids = torch.tensor(stop_token_ids)
        if self.use_vllm and self.vllm_mode == "colocate" and self.vllm_tensor_parallel_size > 1:
            tp, acc = self.vllm_tensor_parallel_size, self.accelerator; pair = acc.process_index // tp
            def same(digest):
                got = [None] * tp; torch.distributed.all_gather_object(got, digest, group=self.tp_group); return len(set(got)) == 1
            self.llm.generate = lockstep(  # seed: run seed, pair and optimizer step
                self.llm.generate, torch.cuda.default_generators[acc.device.index],
                lambda: ((self.args.seed * 1_000_003 + pair) * 1_000_003 + self.state.global_step) % 2**63, same)

    def _finished(self, out):
        """1 if a completion ended on a stop token: its last id (padding included; Qwen pads with
        <|endoftext|>) is one. math_accuracy applies the same rule to the same ids."""
        ids = out["completion_ids"]
        return torch.isin(ids[:, -1], self.stop_ids.to(ids.device)).float()

    def _gathered(self, values, like):
        if values is None or len(values) != len(like) or any(v is None for v in values):
            raise RuntimeError("a reward function returned no value for some completion")
        return self.accelerator.gather(like.new_tensor(values, dtype=torch.float32)).double().cpu().numpy()

    def _generate_and_score_completions(self, inputs):
        for f in self.reward_funcs: f.last = None
        out = super()._generate_and_score_completions(inputs)
        adv, G, logs, acc = out["advantages"], self.num_generations, self._textual_logs, self.accelerator
        n = len(adv); local = slice(acc.process_index * n, (acc.process_index + 1) * n)
        r, f = (self._gathered(x.last, adv) for x in self.reward_funcs)  # global, in TRL's order
        d = acc.gather(self._finished(out)).cpu().numpy()
        # every step: the recorded rewards are TRL's own (same values, same order) and reproduce its advantages
        if not np.isin(r, (0, 1)).all(): raise RuntimeError("math_accuracy must be 0/1")
        for name, v in zip(self.reward_func_names, (r, f)):
            if not np.array_equal(v, np.asarray(list(logs["rewards"][name])[-len(v):], dtype=float)):
                raise RuntimeError(f"recorded {name} values differ from TRL's")
        if not np.allclose(adv.double().cpu().numpy(), group_advantages(r, G, scale=self.scale_rewards)[local], rtol=1e-5, atol=1e-5):
            raise RuntimeError("TRL's advantages are not those of math_accuracy alone")
        p = apply_feedback(self.feedback_estimator, adv, adv.new_tensor(r[local]), self.feedback_weight)
        phi = format_advantages(f, d, G)
        a = p + self.format_weight * adv.new_tensor(phi[local]) if self.format_weight else p
        if not torch.isfinite(a).all(): raise RuntimeError("non-finite advantages")
        out["advantages"] = a
        final = acc.gather(a).tolist()  # TRL's completion table shows the advantages used, not its own
        for _ in final: logs["advantages"].pop()
        logs["advantages"].extend(final)
        eos = acc.gather((out["completion_ids"] == self.processing_class.eos_token_id).any(1).float()).cpu().numpy()
        stats = feedback_stats(acc.gather(p).float().cpu().numpy(), r, G) | {
            "format_mass": float(np.abs(self.format_weight * phi).mean()), "endoftext_stop": float(np.mean((d == 1) & (eos == 0)))}
        if d.any(): stats["format_finished"] = float(f[d == 1].mean())
        mode = "train" if self.model.training else "eval"
        for k, v in stats.items(): self._metrics[mode][f"feedback/{k}"].append(v)
        return out


def check_args(fa, ta):
    if trl.__version__ != TRL_VERSION: raise RuntimeError(f"needs trl=={TRL_VERSION}, found {trl.__version__}")
    if fa.feedback_estimator not in ESTIMATORS: raise ValueError(f"feedback_estimator must be one of {ESTIMATORS}")
    if not 0 <= fa.feedback_weight <= 1: raise ValueError("feedback_weight must be in [0, 1]")
    if fa.format_weight < 0: raise ValueError("format_weight must be >= 0")
    if ta.reward_weights is not None:
        raise ValueError("leave reward_weights unset: the script fixes TRL's to [1, 0] and adds the format term itself (--format_weight)")
    if ta.loss_type != LOSS_TYPE[fa.feedback_estimator]:
        raise ValueError(f"{fa.feedback_estimator} needs loss_type={LOSS_TYPE[fa.feedback_estimator]} (got {ta.loss_type})")
    if fa.feedback_estimator == "weighted_grpo" and not ta.scale_rewards: raise ValueError("weighted_grpo needs scale_rewards=true")
    if fa.feedback_estimator == "raw" and ta.mask_truncated_completions: raise ValueError("raw needs mask_truncated_completions=false (unbiased)")
    if ta.num_iterations != 1: raise ValueError("num_iterations must be 1 (on-policy, clip inactive)")
    if ta.beta != 0: raise ValueError("beta must be 0: KL would give uniform groups a gradient and break the raw estimator's equal mean")
    if fa.check_caps:
        cfg = json.loads((ROOT / fa.data_config).read_text(encoding="utf-8"))
        if ta.max_completion_length != cfg["max_response_tokens"]:
            raise ValueError(f"max_completion_length {ta.max_completion_length} != data cap {cfg['max_response_tokens']}")
        if ta.max_prompt_length < cfg["max_prompt_tokens"]: raise ValueError("max_prompt_length below the data prompt limit")


def swanlab_callbacks(ta):
    """--report_to swanlab: SwanLab's own transformers callback in place of transformers 4.52's, which calls
    swanlab.get_run() expecting None; SDK >= 0.9 (needed by SwanLab cloud) raises instead. SwanLab itself reads the
    project from $SWANLAB_PROJ_NAME; SDK >= 0.9 parses $SWANLAB_PROJECT as JSON settings, so a plain name there fails."""
    if "swanlab" not in (ta.report_to or []): return []
    if "SWANLAB_PROJECT" in os.environ:
        raise SystemExit("unset SWANLAB_PROJECT (swanlab >= 0.9 parses it as JSON) and set SWANLAB_PROJ_NAME=<project> instead")
    from swanlab.integration.transformers import SwanLabCallback
    ta.report_to = [r for r in ta.report_to if r != "swanlab"]
    return [SwanLabCallback(experiment_name=ta.run_name)]


def build_trainer(fa, ta, ma, reward_funcs=None, trainer_cls=None):
    """Dataset, tokenizer, model (open-r1 helpers), the two rewards from open-r1's registry and the trainer.
    scripts/smoke_test_grpo.py reuses it and passes fixed-pattern rewards as `reward_funcs`."""
    train = datasets.load_dataset("json", data_files={"train": str(ROOT / fa.train_file)}, split="train")
    tokenizer, model = get_tokenizer(ma, ta), get_model(ma, ta)
    stop = stop_token_ids(tokenizer, model)
    sa = GRPOScriptArguments(dataset_name=fa.train_file, reward_funcs=list(REWARD_FUNCS))  # dataset_name only satisfies open-r1's check
    ta.reward_weights = list(TRL_REWARD_WEIGHTS)
    trainer = (trainer_cls or FeedbackGRPOTrainer)(
        model=model, reward_funcs=reward_funcs or get_reward_funcs(sa, stop_token_ids=stop), args=ta, train_dataset=train,
        peft_config=get_peft_config(ma), callbacks=get_callbacks(ta, ma) + swanlab_callbacks(ta), processing_class=tokenizer,
        feedback_estimator=fa.feedback_estimator, feedback_weight=fa.feedback_weight, format_weight=fa.format_weight, stop_token_ids=stop)
    return trainer, tokenizer


def main(fa, ta, ma):
    check_args(fa, ta)
    if fa.completions_per_step and ta.generation_batch_size != fa.completions_per_step:
        raise SystemExit(f"{ta.per_device_train_batch_size} x {ta.world_size} GPUs x {ta.gradient_accumulation_steps} = {ta.generation_batch_size} "
                         f"completions per update, the config wants {fa.completions_per_step}: adjust --gradient_accumulation_steps")
    set_seed(ta.seed)
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout)])
    level = ta.get_process_log_level(); logger.setLevel(level)
    datasets.utils.logging.set_verbosity(level); transformers.utils.logging.set_verbosity(level)
    logger.info(f"feedback {asdict(fa)}")

    last_checkpoint = get_last_checkpoint(ta.output_dir) if os.path.isdir(ta.output_dir) else None
    trainer, tokenizer = build_trainer(fa, ta, ma)
    result = trainer.train(resume_from_checkpoint=ta.resume_from_checkpoint or last_checkpoint)
    trainer.log_metrics("train", result.metrics); trainer.save_metrics("train", result.metrics); trainer.save_state()
    trainer.model.generation_config.eos_token_id = tokenizer.eos_token_id  # as in open-r1
    trainer.save_model(ta.output_dir)
    if trainer.accelerator.is_main_process:
        Path(ta.output_dir, "feedback.json").write_text(json.dumps(
            {**asdict(fa), "rewards": list(REWARD_FUNCS), "stop_token_ids": trainer.stop_ids.tolist(), "loss_type": ta.loss_type,
             "seed": ta.seed, "model": ma.model_name_or_path, "trl": trl.__version__}, indent=2) + "\n")


if __name__ == "__main__":
    parser = TrlParser((FeedbackArguments, GRPOConfig, ModelConfig))
    main(*parser.parse_args_and_config())
