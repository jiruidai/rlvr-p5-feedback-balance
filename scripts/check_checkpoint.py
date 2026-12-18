"""Check an SFT checkpoint before RL: chat template, EOS ids, context length, sampled generations
(stop rate, answer reward, and the share of finished answers in open-r1's <think>/<answer> format).

  python scripts/check_checkpoint.py <checkpoint dir> [--fix] [--generate 8] [--max-new-tokens N]
Exits 1 if any check fails.
"""
import argparse, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llm.data_prep import load_config, read_jsonl, render_prompt
from llm.math_answer import score_response

IM_END, ENDOFTEXT = 151645, 151643
EOS_IDS = [IM_END, ENDOFTEXT]


def eos_ok(tokenizer_eos, gen_eos):
    """The tokenizer must stop on <|im_end|> and generation_config.eos_token_id (int or list) must hold both ids."""
    ids = [gen_eos] if isinstance(gen_eos, int) else list(gen_eos or [])
    return tokenizer_eos == "<|im_end|>" and all(i in ids for i in EOS_IDS)


def context_ok(max_positions, prompt_tokens, response_tokens): return max_positions is not None and max_positions >= prompt_tokens + response_tokens


def template_mismatches(tok, rows, system):
    """(expected, got) for each row whose HF chat template differs from llm.data_prep.render_prompt."""
    bad = []
    for r in rows:
        got = tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        want = render_prompt(system, r["prompt"][-1]["content"])
        if got != want: bad.append((want, got))
    return bad


def report(name, ok, msg="", warn=False):
    print(f"{'PASS' if ok else 'WARN' if warn else 'FAIL'} {name}" + (f": {msg}" if msg else "")); return bool(ok or warn)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint_dir", metavar="CHECKPOINT_DIR"); ap.add_argument("--config", default=str(ROOT / "configs/llm/data.json"))
    ap.add_argument("--fix", action="store_true"); ap.add_argument("--generate", type=int, default=8); ap.add_argument("--max-new-tokens", type=int)
    args = ap.parse_args(argv)
    import torch
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    cfg, d, cuda = load_config(args.config), args.checkpoint_dir, torch.cuda.is_available()
    tok, mcfg, ok = AutoTokenizer.from_pretrained(d), AutoConfig.from_pretrained(d), True
    src = ROOT / "data/grpo/train.jsonl"
    rows = read_jsonl(src) if src.exists() else []
    trows = rows[:5] or [{"prompt": [{"role": "system", "content": cfg["system_prompt"]}, {"role": "user", "content": "What is 1+1?"}]}]

    bad = template_mismatches(tok, trows, cfg["system_prompt"])
    ok &= report("template", not bad, f"{len(trows)} prompts checked" if not bad else f"{len(bad)} of {len(trows)} differ")
    for want, got in bad[:2]: print(f"  expected: {want!r}\n  got:      {got!r}")

    # Why EOS matters: the base models' tokenizer and generation_config only stop at <|endoftext|>, while
    # LLaMA-Factory's qwen template trains answers to end with <|im_end|>. Without this fix vLLM does not
    # stop at <|im_end|>, TRL then treats every answer as truncated and puts padding into the loss.
    def gen_eos():
        try: return GenerationConfig.from_pretrained(d).eos_token_id
        except OSError: return None
    before = (tok.eos_token, gen_eos())
    if not eos_ok(*before) and args.fix:
        tok.eos_token = "<|im_end|>"; tok.save_pretrained(d)
        try: gc = GenerationConfig.from_pretrained(d)
        except OSError: gc = GenerationConfig.from_model_config(mcfg)
        gc.eos_token_id = list(EOS_IDS); gc.save_pretrained(d)
        print(f"  fixed: tokenizer.eos_token {before[0]!r} -> {tok.eos_token!r}; generation_config.eos_token_id {before[1]} -> {EOS_IDS}")
    after = (tok.eos_token, gen_eos())
    ok &= report("eos", eos_ok(*after), f"tokenizer.eos_token={after[0]!r} generation_config.eos_token_id={after[1]}" + ("" if args.fix or eos_ok(*after) else " (use --fix to repair)"))

    need = cfg["max_prompt_tokens"] + cfg["max_response_tokens"]
    ok &= report("context", context_ok(mcfg.max_position_embeddings, cfg["max_prompt_tokens"], cfg["max_response_tokens"]),
                 f"max_position_embeddings={mcfg.max_position_embeddings} need {need}")

    if args.generate > 0:
        from transformers import AutoModelForCausalLM
        from open_r1.rewards import format_reward  # the GRPO format reward (open-r1's, unchanged)
        mnt = args.max_new_tokens or (cfg["max_response_tokens"] if cuda else 256)
        model = AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.bfloat16 if cuda else torch.float32)
        model.to("cuda" if cuda else "cpu").eval()
        prompts = (rows or trows)[:args.generate]; stopped, rewards, fmt = 0, [], []
        for r in prompts:
            ids = tok(tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True), return_tensors="pt").to(model.device)
            with torch.no_grad(): out = model.generate(**ids, do_sample=True, temperature=1.0, eos_token_id=EOS_IDS, max_new_tokens=mnt, pad_token_id=tok.pad_token_id)
            new = out[0, ids["input_ids"].shape[1]:]; fin = len(new) < mnt or int(new[-1]) in EOS_IDS; stopped += fin
            text = tok.decode(new, skip_special_tokens=True)
            rewards.append(float(score_response(text, r["solution"], finished=fin)[0]) if "solution" in r else 0.0)
            if fin: fmt.append(format_reward([[{"content": text}]])[0])  # GRPO scores format on finished answers only
        frac = stopped / len(prompts)
        full = mnt == cfg["max_response_tokens"]
        ok &= report("generate", frac >= 0.5, f"stopped {frac:.2f} of {len(prompts)} before {mnt} tokens, mean reward {sum(rewards) / len(rewards):.3f}"
                     + ("" if full else " (limit below the data cap, not binding)"), warn=not full)
        report("format", fmt and sum(fmt) / len(fmt) >= 0.9, f"{sum(fmt):.0f} of {len(fmt)} finished answers in open-r1's <think>/<answer> format"
               if fmt else "no finished answer to check", warn=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__": main()
