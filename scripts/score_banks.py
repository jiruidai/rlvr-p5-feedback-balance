"""Score every bank of one model on one data set (scripts/generate_bank.py): Pass@1, Pass@5 and Pass@10 with no
budget and within 1, 4 and 8 caps L of generated tokens (llm.bank_metrics), one file per budget. Figures, seed
means, intervals and the hypotheses come later, from these files only (scripts/analyze_banks.py).

  python scripts/score_banks.py results/banks/<model>/math500 --out results/scores/<model>/math500

Each folder in the banks folder that holds a finished bank (settings.json) is one row. Its name gives the label:
`sft`, or `a1.0@s1` for the run folder a1.0 (condition a1.0, training seed s1). The files:
  no_budget.csv, budget_1L.csv, budget_4L.csv, budget_8L.csv   label, condition, seed, problems, pass1, pass5, pass10
  checks.csv       truncation, unparsed answers, length, format and stop-token rates, texts shared with sft
  per_problem.csv  every number per problem and bank
A bank with one response per problem (GSM8K) has Pass@1 with no budget only. The banks must share the data file
and decoding (settings.json). The --out folder holds only numbers computed from the banks, so it is rebuilt each
time and always covers every finished bank.
"""
import argparse, csv, json, re, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from llm.bank_metrics import BUDGETS, KS, MULTIPLES, RESULTS, bank_summary, group_by_prompt, metric, read_bank
from llm.data_prep import load_config

CHECKS = ("capped_rate", "unparsed_rate", "mean_tokens", "format_rate", "stop_token_rate")
BASELINE = "sft"  # the SFT bank; the RL banks share its sampling seeds
SAME_TEXT_WARN = 0.5  # with shared seeds, an adapter that was not applied reproduces the baseline's texts


def parse_label(s):
    c, _, seed = s.partition("@"); return c, (seed or None)


def label_of(name):
    """Bank folder -> label: a1.0 -> a1.0@s1 (training seed 1 unless the folder says -s<k>), a1.0-s2 -> a1.0@s2,
    raw-a0.5 -> raw-a0.5@s1; other folders (sft, base) keep their name."""
    m = re.fullmatch(r"((?:raw-)?a[\d.]+)(?:-(s\d+))?", name)
    return f"{m[1]}@{m[2] or 's1'}" if m else name


def budget_file(m): return "no_budget.csv" if m is None else f"budget_{m}L.csv"


FILES = {budget_file(m) for m in BUDGETS} | {"checks.csv", "per_problem.csv"}


def find_banks(d):
    """{label: bank.jsonl} of the finished banks in folder d (sft first, then by name), and the unfinished folders."""
    d = Path(d)
    if not d.is_dir(): raise SystemExit(f"no banks folder {d}")
    dirs = sorted((p for p in d.iterdir() if p.is_dir()), key=lambda p: (p.name != BASELINE, p.name))
    done = [p for p in dirs if (p / "settings.json").exists() and (p / "bank.jsonl").exists()]
    banks = {label_of(p.name): p / "bank.jsonl" for p in done}
    if len(banks) != len(done): raise SystemExit(f"two bank folders in {d} give the same label")
    return banks, [p.name for p in dirs if p not in done]


def common_settings(paths):
    """{label: bank path} -> the decoding they share: all banks must come from the same data file and decoding."""
    keyed = {l: (lambda s: {"data_sha256": s.get("data_sha256"), **s.get("decoding", {})})(json.loads((p.parent / "settings.json").read_text(encoding="utf-8")))
             for l, p in paths.items()}
    first = next(iter(keyed.values()))
    if any(k != first for k in keyed.values()): raise SystemExit("banks differ in data file or decoding:\n" + "\n".join(f"  {l}: {k}" for l, k in keyed.items()))
    return first


def text_keys(records): return {(str(r["prompt_id"]), r["sample_index"]): hash(r["text"]) for r in records}


def same_text_share(a, b):
    """Share of the (problem, sample) pairs two banks have in common whose texts are identical."""
    common = [k for k in a if k in b]
    return float(np.mean([a[k] == b[k] for k in common])) if common else None


def score(label, path, cap):
    """One bank's per-problem rows and means (bank_summary), its sampling seeds and text hashes; the records are not kept."""
    recs = read_bank(path)
    if any(r.get("seed") is None for r in recs): raise SystemExit(f"{label}: records without a sample seed (made before the per-sample seed rule); generate the bank again")
    n = min(len(v) for v in group_by_prompt(recs).values())
    rows, agg = bank_summary(recs, cap, [k for k in KS if k <= n], MULTIPLES)
    cond, seed = parse_label(label)
    return {"label": label, "condition": cond, "seed": seed, "n": n, "rows": rows, "agg": agg,
            "seeds": {r["seed"] for r in recs}, "texts": text_keys(recs)}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def show(banks):
    """The results, one column group per budget."""
    cols = [(m, k) for m in BUDGETS for k in KS if any(metric(k, m) in b["agg"] for b in banks)]
    ms, w, name = list(dict.fromkeys(m for m, _ in cols)), max(len(b["label"]) for b in banks) + 2, lambda m: "no budget" if m is None else f"{m}L"
    gw = {m: max(8 * sum(x == m for x, _ in cols), len(name(m))) for m in ms}
    line = lambda first, cell: print(f"{first:<{w}}" + "  ".join("".join(cell(m, k) for x, k in cols if x == m).rjust(gw[m]) for m in ms))
    print(f"{'':<{w}}" + "  ".join(f"{name(m):^{gw[m]}}" for m in ms))
    line("", lambda m, k: f"{'Pass@' + str(k):>8}")
    for b in banks: line(b["label"], lambda m, k: f"{'':>8}" if b["agg"].get(metric(k, m)) is None else f"{b['agg'][metric(k, m)]:>8.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("banks", help="a results/banks/<model>/<data set> folder of scripts/generate_bank.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    paths, unfinished = find_banks(a.banks)
    if unfinished: print(f"not scored (no settings.json: still sampling, or failed): {', '.join(unfinished)}")
    if not paths: raise SystemExit(f"no finished bank in {a.banks}")
    out = Path(a.out)
    if out.exists() and not (out.is_dir() and {p.name for p in out.iterdir()} <= FILES): raise SystemExit(f"{out} is not a scores folder of this script; give another --out")
    cap = common_settings(paths).get("max_tokens") or load_config(ROOT / "configs/llm/data.json")["max_response_tokens"]  # truncated responses cost the banks' own cap
    banks = [score(l, p, cap) for l, p in paths.items()]
    if len({frozenset(b["seeds"]) for b in banks}) > 1:
        print("WARNING: the banks were sampled with different --seed values, so their paired comparisons lose the shared random numbers")
    base = next((b for b in banks if b["label"] == BASELINE), None)
    same = {b["label"]: same_text_share(base["texts"], b["texts"]) for b in banks if base and b is not base}
    for l, s in same.items():
        if s is not None and s > SAME_TEXT_WARN: print(f"WARNING: {l} repeats {s:.0%} of {BASELINE}'s texts; was its adapter applied?")

    tmp = out.with_name(out.name + ".tmp"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True); files = []
    for m in BUDGETS:  # one file per budget: Pass@1, Pass@5 and Pass@10 of every bank
        cols = [metric(k, m) for k in KS if any(metric(k, m) in b["agg"] for b in banks)]
        if not cols: continue
        write_csv(tmp / budget_file(m), [{"label": b["label"], "condition": b["condition"], "seed": b["seed"], "problems": len(b["rows"]),
                                          **{c.split("_")[0]: b["agg"].get(c) for c in cols}} for b in banks]); files.append(budget_file(m))
    checks = [{"label": b["label"], "problems": len(b["rows"]), "responses": b["n"], **{k: b["agg"].get(k) for k in CHECKS},
               "same_text_as_sft": same.get(b["label"])} for b in banks]
    write_csv(tmp / "checks.csv", checks)
    cols = [c for c in ("n", "correct") + RESULTS if any(c in b["rows"][0] for b in banks)]
    write_csv(tmp / "per_problem.csv", [{"label": b["label"], "prompt_id": r["prompt_id"], **{c: r.get(c) for c in cols}} for b in banks for r in b["rows"]])
    if out.exists(): shutil.rmtree(out)
    tmp.rename(out)  # the new scores replace the old ones only once they are complete

    many = lambda k, word: f"{k} {word}" + "s" * (k != 1)
    print(f"\n{a.banks}: {many(len(banks), 'bank')}, {many(len(banks[0]['rows']), 'problem')}, {many(banks[0]['n'], 'response')} per problem")
    show(banks)
    keys = [k for k in list(checks[0])[1:] if any(c[k] is not None for c in checks)]
    w = max(len(b["label"]) for b in banks) + 2
    print(f"\n{'checks':<{w}}" + "".join(f"{k:>{len(k) + 2}}" for k in keys))
    for c in checks: print(f"{c['label']:<{w}}" + "".join(f"{'':>{len(k) + 2}}" if c[k] is None else f"{c[k]:>{len(k) + 2}.4g}" for k in keys))
    print(f"scores in {out}: {', '.join(files)}, checks.csv, per_problem.csv")


if __name__ == "__main__": main()
