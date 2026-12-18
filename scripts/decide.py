"""The proposal's conclusions across models (H1, H2, H3, step two) from the per-model decisions.

  python scripts/decide.py --model qwen2.5-math-1.5b=results/analysis/qwen2.5-math-1.5b/math500 \
      --model qwen2.5-1.5b=results/analysis/qwen2.5-1.5b/math500 --model qwen2.5-3b=results/analysis/qwen2.5-3b/math500 \
      --out results/<new-dir>
Each DIR (or file) is the decision.json that scripts/analyze_banks.py wrote with --modes and --endpoints.
Writes hypotheses.json (llm.hypotheses.combine); the rules are in llm/hypotheses.py and README Part 2, step 4.
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llm.hypotheses import combine


def load(specs):
    verdicts = {}
    for s in specs:
        if "=" not in s: raise SystemExit(f"--model needs NAME=DIR, got {s!r}")
        name, path = s.split("=", 1); p = Path(path)
        if name in verdicts: raise SystemExit(f"duplicate model {name!r}")
        verdicts[name] = json.loads(((p / "decision.json") if p.is_dir() else p).read_text(encoding="utf-8"))
    return verdicts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, metavar="NAME=DIR"); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try: res = combine(load(a.model))
    except ValueError as e: raise SystemExit(f"decide: {e}")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    with open(out / "hypotheses.json", "w", encoding="utf-8", newline="\n") as f: f.write(json.dumps(res, indent=2) + "\n")
    for m, v in res["per_model"].items(): print(f"{m:<24} H1 pattern {'yes' if v['H1'] else 'no ':<4} budget gap {'strong' if v['H2_budget'] else 'weak'}")
    print(f"H1 {'supported' if res['H1']['supported'] else 'not supported'} ({len(res['H1']['models'])} of {len(res['models'])} models)")
    print(f"H2 {res['H2']['verdict']}")
    print(f"H3 {'supported' if res['H3']['supported'] else 'not supported'}")
    if "step_two" in res:
        st = res["step_two"]
        print(f"step two{'' if st['binding'] else ' (not binding: H1 not supported)'}: balanced winners {st['winners'] or 'none'}"
              + (f"; one endpoint best on every metric: {st['endpoint_best_on_all']}" if st["endpoint_best_on_all"] else ""))
        for k, v in st["by_mode"].items(): print(f"  {k:<12} mean shortfall {v['mean_shortfall']:.4f}  within {res['delta']} in {v['balanced_in'] or 'no model'}")


if __name__ == "__main__": main()
