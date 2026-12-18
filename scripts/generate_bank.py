"""Sample a response bank with vLLM and score it with the shared checker (Linux GPU server).

  python scripts/generate_bank.py --model checkpoints/sft/<model> [--lora runs/grpo/<model>/<run>] \
      --data data/eval/math500.jsonl --final-test --seed 10 --out results/banks/<new-dir>
  python scripts/generate_bank.py --model model/Qwen2.5-3B --fewshot 4 \
      --data data/eval/gsm8k_test.jsonl --final-test --out results/banks/<new-dir>   # harness check of a base model

Every (problem i, sample j) is its own vLLM request with seed seed*10^7 + 1000*i + j (sample_seed): the
samples are independent within and across problems, banks made with different --seed share no random
stream, and a smaller --n gives a prefix of a larger bank. The README fixes one --seed per model and
data set. Decoding (temperature, top-p, cap) defaults to configs/llm/data.json, and --final-test banks
must use it. --fewshot K is the GSM8K harness check of an original base model: Qwen's K-shot plain-text
prompt (configs/llm/data.json fewshot_gsm8k), greedy, one response, stop at the next question.
Writes bank.jsonl (one record per response; prompt_id is the problem's line number in --data) and
settings.json into --out, a new folder made once sampling is done. Files under data/eval/ need --final-test;
pilots sample data/grpo/train.jsonl.
"""
import argparse, datetime, json, sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llm.data_prep import fewshot_prompt, load_config, read_jsonl, sha256
from llm.math_answer import score_response

STOP_IDS = [151645, 151643]  # <|im_end|>, <|endoftext|>
FEWSHOT_STOP = ["\n\nQuestion:"]  # Qwen2.5-Math evaluation/math_eval.py, prompt type "cot"
FEWSHOT_MAX_TOKENS = 2048  # Qwen2.5-Math evaluation default (max_tokens_per_call)
CONFIG = ROOT / "configs/llm/data.json"


def sample_seed(seed, i, j):
    """vLLM seed of sample j of problem i: banks with different --seed never share a stream, and the
    seed of a sample does not depend on --n."""
    if seed < 0 or not 0 <= i < 10**4 or not 0 <= j < 1000: raise ValueError(f"seed rule needs seed >= 0, i < 10^4, j < 1000 (got {seed}, {i}, {j})")
    return seed * 10**7 + 1000 * i + j


def guard_test_set(path, final_test):
    """The held-out sets under data/eval/ are touched only for the final evaluation."""
    p, ev = Path(path).resolve(), (ROOT / "data" / "eval").resolve()
    if (ev == p or ev in p.parents) and not final_test: raise SystemExit(f"refusing to read {p}: it is under data/eval/ (pass --final-test for the final evaluation)")


def set_decoding(args, cfg):
    """Fill the decoding defaults from configs/llm/data.json (Qwen's greedy single response for --fewshot)
    and refuse settings the evaluation does not allow."""
    fs = args.fewshot > 0
    if not 0 <= args.fewshot <= len(cfg["fewshot_gsm8k"]): raise SystemExit(f"--fewshot takes 1 to {len(cfg['fewshot_gsm8k'])} demonstrations")
    if args.n is None: args.n = 1 if fs else 16
    if args.temperature is None: args.temperature = 0.0 if fs else cfg["eval_temperature"]
    if args.top_p is None: args.top_p = 1.0 if fs else cfg["eval_top_p"]
    if args.max_tokens is None: args.max_tokens = FEWSHOT_MAX_TOKENS if fs else cfg["max_response_tokens"]
    if args.n < 1: raise SystemExit("--n must be positive")
    if args.temperature == 0 and args.n != 1: raise SystemExit("temperature 0 (greedy) requires --n 1")
    if args.max_tokens > cfg["max_response_tokens"]: raise SystemExit(f"--max-tokens above the cap {cfg['max_response_tokens']}")
    if fs:
        if (args.temperature, args.n) != (0, 1) or args.lora: raise SystemExit("--fewshot is the greedy harness check of a base model: temperature 0, --n 1, no --lora")
    elif args.final_test:
        pinned = {"temperature": cfg["eval_temperature"], "top_p": cfg["eval_top_p"], "max_tokens": cfg["max_response_tokens"]}
        bad = {k: [getattr(args, k), v] for k, v in pinned.items() if getattr(args, k) != v}
        if bad: raise SystemExit(f"--final-test banks use the decoding in configs/llm/data.json; [given, pinned]: {bad}")


def parse_labels(items):
    out = {}
    for s in items or []:
        if "=" not in s: raise SystemExit(f"--label needs KEY=VALUE, got {s!r}")
        k, v = s.split("=", 1); out[k] = v
    return out


def finished(c):
    """A response stopped on its own: its last token is a stop token (the rule of the GRPO reward), or a
    stop string ended it. vLLM may report a stop on the very last allowed token as finish_reason 'length'."""
    return c.finish_reason == "stop" or (len(c.token_ids) > 0 and c.token_ids[-1] in STOP_IDS)


def make_records(rows, outputs, labels, n, seed, fmt=None):
    """One record per response. `outputs` holds one vLLM RequestOutput per (problem i, sample j), in the
    order i*n + j. fmt is open-r1's format_reward, applied to finished responses (None: not recorded)."""
    if len(outputs) != len(rows) * n: raise ValueError(f"{len(outputs)} outputs for {len(rows)} problems x {n}")
    recs = []
    for i, row in enumerate(rows):
        for j in range(n):
            c = outputs[i * n + j].outputs[0]; fin = finished(c); last = int(c.token_ids[-1]) if len(c.token_ids) else None
            reward, parsed = score_response(c.text, row["solution"], finished=fin)
            recs.append({"prompt_id": row.get("id", i), "sample_index": j, "seed": sample_seed(seed, i, j), "text": c.text, "parsed_answer": parsed,
                         "reward": int(reward), "completion_tokens": len(c.token_ids), "termination": "stop" if fin else "cap",
                         "finish_reason": c.finish_reason, "stop_token": last if last in STOP_IDS else None,
                         "format": int(fmt([[{"content": c.text}]])[0]) if fin and fmt else None, **labels})
    return recs


def sample(args, rows, cfg):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    if args.fewshot: prompts = [fewshot_prompt(r["prompt"][-1]["content"], cfg["fewshot_gsm8k"][:args.fewshot]) for r in rows]
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        prompts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in rows]
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
              seed=args.seed, enable_lora=bool(args.lora), max_lora_rank=args.lora_rank)
    params = [SamplingParams(n=1, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens, seed=sample_seed(args.seed, i, j),
                             stop_token_ids=STOP_IDS, stop=FEWSHOT_STOP if args.fewshot else None, skip_special_tokens=True)
              for i in range(len(rows)) for j in range(args.n)]
    return llm.generate([p for p in prompts for _ in range(args.n)], params, lora_request=LoRARequest("adapter", 1, args.lora) if args.lora else None)


def lora_info(path):
    """The adapter that was evaluated: its weights' sha256 and the run's feedback.json (scripts/grpo_feedback.py)."""
    if not path: return None
    d, out = Path(path), {"path": str(path)}
    if (d / "adapter_model.safetensors").exists(): out["adapter_sha256"] = sha256(d / "adapter_model.safetensors")
    if (d / "feedback.json").exists(): out["feedback"] = json.loads((d / "feedback.json").read_text(encoding="utf-8"))
    return out


def versions():
    out = {}
    for p in ("vllm", "torch", "transformers", "math-verify"):
        try: out[p] = metadata.version(p)
        except Exception as e: out[p] = f"unavailable ({type(e).__name__})"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--lora"); ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, help="responses per problem (default 16; 1 with --fewshot)")
    ap.add_argument("--temperature", type=float); ap.add_argument("--top-p", type=float); ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--limit", type=int)
    ap.add_argument("--fewshot", type=int, default=0, metavar="K", help="K-shot plain-text GSM8K prompt for an original base model (harness check)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85); ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--final-test", action="store_true"); ap.add_argument("--label", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    cfg = load_config(CONFIG)
    guard_test_set(args.data, args.final_test)
    set_decoding(args, cfg)
    labels = parse_labels(args.label)
    rows = read_jsonl(args.data)[:args.limit]
    if rows: sample_seed(args.seed, len(rows) - 1, args.n - 1)  # the seed rule covers the whole bank
    out = Path(args.out)
    if out.exists(): raise SystemExit(f"{out} exists; every bank goes to a new folder")
    fmt = None
    if not args.fewshot:
        from open_r1.rewards import format_reward as fmt  # the GRPO format reward (open-r1's, unchanged)
    recs = make_records(rows, sample(args, rows, cfg), labels, args.n, args.seed, fmt)
    out.mkdir(parents=True)  # only once sampling is done, so a run that dies midway leaves no folder behind
    with open(out / "bank.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in recs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    settings = {"args": vars(args), "decoding": {k: getattr(args, k) for k in ("n", "temperature", "top_p", "max_tokens", "fewshot")},
                "seed_rule": "seed*10^7 + 1000*i + j", "labels": labels, "lora": lora_info(args.lora), "versions": versions(),
                "data_sha256": sha256(args.data), "problems": len(rows), "responses": len(recs),
                "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    with open(out / "settings.json", "w", encoding="utf-8", newline="\n") as f: f.write(json.dumps(settings, indent=2) + "\n")
    k, fin = max(len(recs), 1), [r["format"] for r in recs if r["format"] is not None]
    print(f"problems {len(rows)}  responses {len(recs)}  mean_reward {sum(r['reward'] for r in recs) / k:.4f}  "
          f"truncation {sum(r['termination'] == 'cap' for r in recs) / k:.4f}  unparsed {sum(r['parsed_answer'] is None for r in recs) / k:.4f}  "
          f"mean_tokens {sum(r['completion_tokens'] for r in recs) / k:.1f}" + (f"  format_rate {sum(fin) / len(fin):.4f}" if fin else ""))


if __name__ == "__main__": main()
