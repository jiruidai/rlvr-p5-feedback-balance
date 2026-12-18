"""Statistics of one model's scores (scripts/score_banks.py), after the evaluation: for each budget and condition the
mean and half-range of Pass@1, Pass@5 and Pass@10 over the training seeds, paired prompt bootstrap intervals, the
difficulty groups and per-problem transitions, this model's decision (llm.hypotheses.model_verdict; scripts/decide.py
combines the models) and a figure. It reads the scores only, never the banks.

  python scripts/analyze_banks.py --scores results/scores/<model>/math500 --before sft \
      --modes a1.0 a0.75 a0.5 a0.25 a0.0 --endpoints a1.0 a0.0 \
      --compare sft a1.0 --compare a1.0 a0.0 --out results/analysis/<model>/math500
Writes conditions.csv (one row per budget and condition), transitions.json (difficulty groups and per-problem changes
from --before; the groups come from that same bank, so part of the movement at the group edges is regression to the
mean), bootstrap.json, decision.json and pass_at_k_by_budget.png.
"""
import argparse, collections, csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from llm.bank_metrics import BUDGETS, KS, difficulty_buckets, mean_rows, metric, paired_prompt_bootstrap, problem_transitions
from llm.hypotheses import model_verdict

BOOT_METRICS = ("pass1", "pass5", "pass10", "pass10_4L")  # the decision's metrics


def parse_label(s):
    c, _, seed = s.partition("@"); return c, (seed or None)


def budget_name(m): return "no budget" if m is None else f"{m}L"


def read_scores(d):
    """per_problem.csv of scripts/score_banks.py -> {label: {label, condition, seed, rows, agg}}, numbers as floats."""
    p = Path(d) / "per_problem.csv"
    if not p.exists(): raise SystemExit(f"no per_problem.csv in {d}; score the banks first (scripts/score_banks.py)")
    rows = collections.defaultdict(list)
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f): rows[r.pop("label")].append({k: (v if k == "prompt_id" else float(v)) for k, v in r.items() if v != ""})
    banks = {}
    for label, rs in rows.items():
        c, s = parse_label(label)
        banks[label] = {"label": label, "condition": c, "seed": s, "rows": rs, "agg": {k: float(np.mean([r[k] for r in rs])) for k in rs[0] if k != "prompt_id"}}
    return banks


def per_condition(banks):
    """{condition: {metric: [bank means, one per training seed]}}."""
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for b in banks:
        for k, v in b["agg"].items(): per[b["condition"]][k].append(v)
    return per


def condition_table(per):
    """One row per budget and condition: the seeds and, for Pass@1/5/10, the mean, half-range and per-seed values."""
    out = []
    for m in BUDGETS:
        for c, ms in per.items():
            ks = [k for k in KS if metric(k, m) in ms]
            if not ks: continue
            row = {"budget": budget_name(m), "condition": c, "n_seeds": len(ms[metric(ks[0], m)])}
            for k in ks:
                v = ms[metric(k, m)]
                row.update({f"pass{k}_mean": float(np.mean(v)), f"pass{k}_halfrange": (max(v) - min(v)) / 2, f"pass{k}_seeds": ";".join(f"{x:.6g}" for x in v)})
            out.append(row)
    return out


def seed_table(banks):
    """{condition: {seed: {metric: bank mean}}}, the input of llm.hypotheses.model_verdict."""
    t = collections.defaultdict(dict)
    for b in banks: t[b["condition"]][b["seed"]] = b["agg"]
    return t


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def write_json(path, obj):
    with open(path, "w", encoding="utf-8", newline="\n") as f: f.write(json.dumps(obj, indent=2) + "\n")


def bootstrap(banks, compares, metrics=BOOT_METRICS):
    """Paired prompt bootstrap of B - A for each --compare A B: once per training seed (an unseeded side, the
    SFT baseline, is paired with every seed of the other side) and once on per-problem means over the seeds."""
    by = collections.defaultdict(dict)
    for b in banks: by[b["condition"]][b["seed"]] = b
    out = {}
    for a, c in compares:
        if a not in by or c not in by: raise SystemExit(f"--compare {a} {c}: no such condition")
        sa, sc = by[a], by[c]
        for name, sx in ((a, sa), (c, sc)):
            if None in sx and len(sx) > 1: raise SystemExit(f"condition {name} mixes seeded and unseeded banks")
        if None in sa or None in sc: seeds = sorted((set(sa) | set(sc)) - {None}, key=str) or [None]
        elif set(sa) == set(sc): seeds = sorted(sa, key=str)
        else: raise SystemExit(f"--compare {a} {c}: different training seeds {sorted(sa)} vs {sorted(sc)}")
        pick = lambda sx, s: sx[s] if s in sx else sx[None]
        keys = [m for m in metrics if all(m in b["rows"][0] for b in list(sa.values()) + list(sc.values()))]
        for s in seeds:
            for m in keys: out[f"{a} vs {c}" + (f"@{s}" if s else "") + f" {m}"] = paired_prompt_bootstrap(pick(sa, s)["rows"], pick(sc, s)["rows"], m)
        if len(seeds) > 1:
            ra, rc = (mean_rows([b["rows"] for b in sx.values()], keys) for sx in (sa, sc))
            for m in keys: out[f"{a} vs {c}@seed-mean {m}"] = paired_prompt_bootstrap(ra, rc, m)
    return out


def plot(per, out):
    """Pass@k against k, one panel per budget, one line per condition (seed means)."""
    budgets = [m for m in BUDGETS if any(metric(k, m) in ms for ms in per.values() for k in KS)]
    fig, axes = plt.subplots(1, len(budgets), figsize=(3.6 * len(budgets), 3.4), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], budgets):
        for c, ms in per.items():
            kk = [k for k in KS if metric(k, m) in ms]
            ax.plot(kk, [np.mean(ms[metric(k, m)]) for k in kk], marker="o", label=c, ls="--" if c == "sft" else "-")
        ax.set_xticks(list(KS)); ax.set_xlabel("k"); ax.set_title(budget_name(m))
    axes[0][0].set_ylabel("Pass@k"); axes[0][-1].legend(fontsize=7); fig.tight_layout(); fig.savefig(out / "pass_at_k_by_budget.png", dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True, metavar="DIR", help="a results/scores/<model>/<data set> folder of scripts/score_banks.py")
    ap.add_argument("--before", metavar="LABEL", help="the SFT baseline, the 'before' of the per-problem transitions")
    ap.add_argument("--compare", nargs=2, action="append", default=[], metavar=("A", "B"))
    ap.add_argument("--modes", nargs="+", metavar="CONDITION", help="the weighted_grpo modes the decision compares (alpha 1 ... 0)")
    ap.add_argument("--endpoints", nargs=2, metavar=("POSITIVE", "NEGATIVE"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.endpoints and not a.modes: raise SystemExit("--endpoints needs --modes")
    scores = read_scores(a.scores); banks = list(scores.values())
    if a.before and a.before not in scores: raise SystemExit(f"--before {a.before!r} is not a bank of {a.scores}")
    if a.endpoints and any(k not in b["agg"] for b in banks if b["condition"] in a.modes for k in BOOT_METRICS):
        raise SystemExit(f"the decision needs {BOOT_METRICS} for every mode (check the responses per problem)")
    try: verdict = model_verdict(seed_table(banks), a.modes, *a.endpoints) if a.endpoints else None
    except ValueError as e: raise SystemExit(f"decision: {e}")
    boot = bootstrap(banks, a.compare) if a.compare else None
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)

    per = per_condition(banks)
    write_csv(out / "conditions.csv", condition_table(per))
    if a.before:
        before = scores[a.before]["rows"]; buckets = difficulty_buckets(before)
        conds = collections.defaultdict(list)
        for b in banks:
            if b["label"] != a.before: conds[b["condition"]].append(b["rows"])
        write_json(out / "transitions.json", {
            "bucket_counts": dict(collections.Counter(buckets.values())),
            "banks": {b["label"]: problem_transitions(before, b["rows"], buckets)[1] for b in banks if b["label"] != a.before},
            "conditions_seed_mean": {c: problem_transitions(before, mean_rows(rs, ["correct"]), buckets)[1] for c, rs in conds.items() if len(rs) > 1}})
    if boot is not None: write_json(out / "bootstrap.json", boot)
    if verdict is not None: write_json(out / "decision.json", verdict)
    plot(per, out)

    for m in BUDGETS:  # the seed means, budget by budget
        ks = [k for k in KS if any(metric(k, m) in ms for ms in per.values())]
        if not ks: continue
        print(f"\n{budget_name(m)}\n{'condition':<20}{'seeds':>6}" + "".join(f"{'Pass@' + str(k):>10}" for k in ks))
        for c, ms in per.items(): print(f"{c:<20}{len(ms[metric(ks[0], m)]):>6}" + "".join(f"{np.mean(ms[metric(k, m)]):>10.4f}" for k in ks))


if __name__ == "__main__": main()
