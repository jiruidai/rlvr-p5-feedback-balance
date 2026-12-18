#!/usr/bin/env bash
# Test trained models and score them (README Part 2, step 4). Give one or more model paths:
#   bash scripts/run_eval.sh model/Qwen2.5-Math-1.5B                        # the test-only baseline (zero-shot)
#   bash scripts/run_eval.sh checkpoints/sft/qwen2.5-1.5b                   # the SFT model
#   bash scripts/run_eval.sh runs/grpo/qwen2.5-1.5b/a1.0                     # one GRPO run
#   bash scripts/run_eval.sh runs/grpo/qwen2.5-1.5b                         # every finished GRPO run of the model
# Each model answers MATH-500 (16 responses per problem) and GSM8K (1 response): results/banks/<model>/{math500,gsm8k}/
# <base, sft or run>. Then all banks of the model are scored into results/scores/<model>/{math500,gsm8k}: Pass@1/5/10
# with no budget and within 1L, 4L and 8L (no_budget.csv, budget_1L.csv, ...). Finished banks are kept, so a rerun
# samples only what is missing. GPUS="0 1" (the default) lists the GPUs, one bank per GPU at a time; N=10 samples 10
# responses per problem. A base model answers zero-shot with the same prompt, decoding and seeds as the model's SFT and
# RL banks (the base banks), and also gets the harness check: few-shot GSM8K against its published score.
set -euo pipefail; shopt -s nullglob
gpus=(${GPUS:-0 1}); big=(); small=(); models=(); bases=(); declare -A seen

info() {  # info MODEL: its sampling seed S (MATH-500; GSM8K uses S + 1), harness shots and published GSM8K score
  case $1 in  # published scores: Qwen2.5-Math report, Table 2; Qwen2.5 blog
    qwen2.5-math-1.5b) S=10 SHOTS=8 PUB=76.8 ;;
    qwen2.5-0.5b) S=40 SHOTS=4 PUB=41.6 ;;
    qwen2.5-1.5b) S=20 SHOTS=4 PUB=68.5 ;;
    qwen2.5-3b) S=30 SHOTS=4 PUB=79.1 ;;
    *) echo "unknown model '$1' (qwen2.5-math-1.5b, qwen2.5-0.5b, qwen2.5-1.5b or qwen2.5-3b)" >&2; exit 1 ;;
  esac
}
queue() {  # queue big|small OUT ARGS...: one bank, once; the big MATH-500 banks go first, so the GPUs share them
  local list=$1 out=$2; shift 2
  [ -z "${seen[$out]:-}" ] || return 0; seen[$out]=1
  if [ $list = big ]; then big+=("$out $*"); else small+=("$out $*"); fi
}
banks() {  # banks MODEL NAME ARGS...: the model's MATH-500 and GSM8K banks
  local m=$1 n=$2; shift 2; info $m; models+=($m)
  queue big results/banks/$m/math500/$n "$@" --data data/eval/math500.jsonl --final-test --seed $S${N:+ --n $N}
  queue small results/banks/$m/gsm8k/$n "$@" --data data/eval/gsm8k_test.jsonl --final-test --n 1 --seed $((S + 1))
}
run() {  # run DIR: one GRPO run, checked against the feedback.json that grpo_feedback.py writes when training ends
  python - "$1" <<'EOF' || exit 1
import json, sys
from pathlib import Path
r = Path(sys.argv[1]); sft = Path("checkpoints/sft") / r.parent.name
if not (r / "feedback.json").exists(): sys.exit(f"{r}: not finished (no feedback.json)")
fb, bad = json.loads((r / "feedback.json").read_text(encoding="utf-8")), []
s = int(fb["seed"]); name = ("raw-" if fb["feedback_estimator"] == "raw" else "") + f"a{float(fb['feedback_weight'])}" + (f"-s{s}" if s != 1 else "")  # a1.0, raw-a0.5, a1.0-s2
if r.name != name: bad.append(f"its feedback.json describes {name}")
if Path(fb["model"]).resolve() != sft.resolve(): bad.append(f"it was trained from {fb['model']}, not {sft}")
if bad: sys.exit(f"{r}: " + "; ".join(bad))
EOF
  local m=${1%/*}; m=${m##*/}; banks ${m,,} ${1##*/} --model checkpoints/sft/$m --lora $1
}
add() {  # add PATH: an SFT checkpoint, a GRPO run, a folder of GRPO runs, or a base model
  local p=${1%/} up m r; up=${p%/*}; up=${up##*/}; m=${p##*/}; m=${m,,}
  if [ -f $p/feedback.json ] || [ -f $p/adapter_config.json ]; then run $p
  elif [ -d $p ] && [ $up = sft ]; then banks $m sft --model $p
  elif [ -d $p ] && [ $up = grpo ]; then
    for r in $p/*/; do r=${r%/}; if [ -f $r/feedback.json ]; then run $r; else echo "skipped, not finished (no feedback.json): $r"; fi; done
  elif [ -d $p ] && [ $up = model ]; then banks $m base --model $p; bases+=("$m $PUB")  # zero-shot base banks, then the harness
    queue small results/harness/$m --model $p --fewshot $SHOTS --data data/eval/gsm8k_test.jsonl --final-test
  else echo "not a model: $1 (give checkpoints/sft/<model>, runs/grpo/<model>[/<run>] or model/<base model>)" >&2; exit 1; fi
}
gen() {  # gen GPU OUT ARGS...: one bank (scripts/generate_bank.py), unless it is there already
  local gpu=$1 out=$2 t=$SECONDS; shift 2
  [ -f $out/settings.json ] && return 0
  [ -e $out ] && { echo "$out is incomplete (no settings.json): delete it and rerun" >&2; return 1; }
  mkdir -p ${out%/*}; echo "GPU $gpu  start  $out"
  CUDA_VISIBLE_DEVICES=$gpu python scripts/generate_bank.py "$@" --out $out > $out.log 2>&1 || { echo "FAILED $out (see $out.log)" >&2; return 1; }
  echo "GPU $gpu  done   $out  ($(( (SECONDS - t + 30) / 60 )) min)"
}
lane() { local i ok=0; for ((i = $1; i < ${#todo[@]}; i += ${#gpus[@]})); do gen ${gpus[$1]} ${todo[i]} || ok=1; done; return $ok; }  # lane L: every G-th bank

[ $# -ge 1 ] || { sed -n '2,12p' "$0" >&2; exit 1; }
for p in "$@"; do add "$p"; done
todo=(${big[@]+"${big[@]}"} ${small[@]+"${small[@]}"})
[ ${#todo[@]} -gt 0 ] || { echo "nothing to test" >&2; exit 1; }
left=0; for t in "${todo[@]}"; do set -- $t; [ -f $1/settings.json ] || left=$((left + 1)); done
echo "== ${#todo[@]} banks, $left to sample, on GPU ${gpus[*]}"
pids=(); for ((l = 0; l < ${#gpus[@]}; l++)); do lane $l & pids+=($!); done
ok=0; for p in ${pids[@]}; do wait $p || ok=1; done

for b in ${bases[@]+"${bases[@]}"}; do  # the harness check: within 3 points of the published score
  set -- $b; [ -f results/harness/$1/settings.json ] || continue
  python - results/harness/$1 $2 <<'EOF' || ok=1
import json, sys
from pathlib import Path
h, p = Path(sys.argv[1]), float(sys.argv[2])
r = [json.loads(l)["reward"] for l in open(h / "bank.jsonl", encoding="utf-8") if l.strip()]; a = 100 * sum(r) / len(r); ok = abs(a - p) <= 3
(h / "check.json").write_text(json.dumps({"accuracy": a, "published": p, "pass": ok}, indent=2) + "\n", encoding="utf-8")
print(f"\nharness {h.name}: GSM8K {a:.1f} vs published {p:.1f}: " + ("pass" if ok else f"FAIL, more than 3 points off; look at unparsed and truncation in {h}.log"))
sys.exit(not ok)
EOF
done
for m in $(printf '%s\n' ${models[@]+"${models[@]}"} | sort -u); do  # every bank of the model, the earlier ones included
  for d in math500 gsm8k; do python scripts/score_banks.py results/banks/$m/$d --out results/scores/$m/$d || ok=1; done
done
exit $ok
