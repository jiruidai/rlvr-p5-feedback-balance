"""What the responses of every bank turned out to be: correct, wrong (finished), cut at the cap, or cut in a repetition
loop, with token lengths, and how the Pass@1 change from the sft bank splits into finishing and accuracy.

  python scripts/bank_outcomes.py results/banks --out results/analysis/outcomes

Scans results/banks/<model>/<data>/<label>/ (folders with bank.jsonl and settings.json) and writes outcomes.csv (one row
per bank), per_problem.csv and decomposition.csv (sft -> every other label, llm.bank_metrics.decompose).
"""
import argparse, csv, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from llm.bank_metrics import decompose, group_by_prompt, looping, outcome, read_bank

BASELINE = "sft"


def find(root):
    """[(model, data, label, bank path)] sorted by model, data, then sft/base first and the rest by name."""
    root = Path(root)
    if not root.is_dir(): raise SystemExit(f"no banks folder {root}")
    out = [(m.name, d.name, l.name, l / "bank.jsonl") for m in root.iterdir() if m.is_dir() for d in m.iterdir() if d.is_dir()
           for l in d.iterdir() if l.is_dir() and (l / "bank.jsonl").exists() and (l / "settings.json").exists()]
    return sorted(out, key=lambda x: (x[0], x[1], x[2] not in (BASELINE, "base"), x[2]))


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def mean(x): return float(np.mean(x)) if len(x) else None


def analyse(recs):
    """One bank -> (outcomes row without ids, per-problem rows)."""
    o = [outcome(r) for r in recs]; lp = [x == "cap" and looping(r["text"]) for x, r in zip(o, recs)]; n = len(recs)
    tok = lambda s: mean([r["completion_tokens"] for x, r in zip(o, recs) if s is None or x == s])
    c, w = o.count("correct"), o.count("wrong")
    row = {"problems": len({r["prompt_id"] for r in recs}), "responses": n, "correct": c / n, "wrong": w / n, "cap": o.count("cap") / n, "loop": sum(lp) / n,
           "acc_finished": c / (c + w) if c + w else None, "tokens_mean": tok(None), "tokens_correct": tok("correct"), "tokens_wrong": tok("wrong")}
    ids = {id(r): l for r, l in zip(recs, lp)}; per = []
    for pid, bank in sorted(group_by_prompt(recs).items()):
        oo = [outcome(r) for r in bank]
        per.append({"prompt_id": pid, "n": len(bank), "finished": sum(x != "cap" for x in oo), "correct": oo.count("correct"), "loop": sum(ids[id(r)] for r in bank)})
    return row, per


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("banks", help="the results/banks folder")
    ap.add_argument("--out", required=True, help="new folder")
    a = ap.parse_args(argv)
    found = find(a.banks)
    if not found: raise SystemExit(f"no finished bank under {a.banks}")
    out = Path(a.out)
    if out.exists(): raise SystemExit(f"{out} exists; give a new --out")
    rows, pers = [], []
    for m, d, l, p in found:
        row, per = analyse(read_bank(p)); rows.append({"model": m, "data": d, "label": l, **row}); pers += [{"model": m, "data": d, "label": l, **r} for r in per]
        print(f"{m}/{d}/{l}", flush=True)
    key = lambda r: (r["model"], r["data"])
    dec = []
    for k in dict.fromkeys(key(r) for r in rows):
        base = [r for r in pers if key(r) == k and r["label"] == BASELINE]
        if not base: continue
        strip = lambda r: {c: r[c] for c in ("prompt_id", "n", "finished", "correct")}
        for l in dict.fromkeys(r["label"] for r in pers if key(r) == k and r["label"] != BASELINE):
            dec.append({"model": k[0], "data": k[1], "label": l, **decompose([strip(r) for r in base], [strip(r) for r in pers if key(r) == k and r["label"] == l])})
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "outcomes.csv", rows); write_csv(out / "per_problem.csv", pers); write_csv(out / "decomposition.csv", dec)
    cols = list(rows[0]); f = lambda v: "" if v is None else f"{v:.4g}" if isinstance(v, float) else str(v)
    w = [max(len(c), *(len(f(r[c])) for r in rows)) for c in cols]
    print("\n" + "  ".join(c.rjust(x) for c, x in zip(cols, w)))
    for r in rows: print("  ".join(f(r[c]).rjust(x) for c, x in zip(cols, w)))
    print(f"\nwritten to {out}")


if __name__ == "__main__": main()
