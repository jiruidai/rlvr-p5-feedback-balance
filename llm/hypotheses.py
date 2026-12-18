"""The proposal's decision rules, fixed before the test set is read (README Part 2, step 4).

One model: table[mode][seed][metric] holds bank means of the weighted_grpo modes (alpha in
{1, .75, .5, .25, 0}; the SFT baseline and the raw control are not modes) for pass1, pass5, pass10
and pass10_4L (Pass@10 within a budget of 4 caps, llm.bank_metrics). Every mode must have the same
training seeds; gaps pair runs by seed (pass1: positive - negative; pass10 and pass10_4L: negative - positive).
  strong(k)   mean gap >= TAU and the gap is positive in every seed ("the same direction in every run")
  best(a, k)  no other mode's seed mean exceeds a's by TAU or more (smaller gaps are negligible)
  H1_m        strong(pass1) and strong(pass10) and best(positive, pass1) and best(negative, pass10)
Across models (combine): H1 holds in at least two models, H3 in all three. H2 needs H1 and at least
two models with H1_m and strong(pass10_4L); otherwise the coverage gain is a sampling-cost trade-off,
and without H1 there is nothing to test. Step two: shortfall(m, a) is the largest gap between the
best mode and mode a over pass1/5/10; a mixture within DELTA in at least two models is a balanced
winner (binding only when H1 holds). Values within EPS of a threshold count as reaching it.
"""
import numpy as np

from llm.bank_metrics import RESULTS

TAU, DELTA, EPS = 0.03, 0.02, 1e-9
GAPS = {"pass1": 1, "pass10": -1, "pass10_4L": -1}  # +1: positive - negative, -1: negative - positive
STEP_TWO = ("pass1", "pass5", "pass10")
REPORT = RESULTS + ("capped_rate", "mean_tokens", "format_rate")  # Pass@1/5/10 per budget, then checks


def model_verdict(table, modes, pos, neg):
    """Decision for one model; JSON-serialisable (scripts/analyze_banks.py writes it as decision.json)."""
    modes = list(modes)
    if pos == neg or pos not in modes or neg not in modes: raise ValueError("the endpoints must be two different modes")
    missing = [m for m in modes if m not in table]
    if missing: raise ValueError(f"no banks for modes {missing}")
    seeds = {m: sorted(table[m], key=str) for m in modes}
    if any(s != seeds[pos] for s in seeds.values()): raise ValueError(f"the modes have different training seeds: {seeds}")
    ss = seeds[pos]
    if not ss: raise ValueError("no runs")
    metrics = [k for k in REPORT if all(k in table[m][s] for m in modes for s in ss)]
    mu = {m: {k: float(np.mean([table[m][s][k] for s in ss])) for k in metrics} for m in modes}
    out = {"modes": modes, "positive": pos, "negative": neg, "seeds": [str(s) for s in ss], "tau": TAU, "delta": DELTA, "means": mu, "gaps": {}}
    for k, sign in GAPS.items():
        if k not in metrics: continue
        g = [sign * (table[pos][s][k] - table[neg][s][k]) for s in ss]
        out["gaps"][k] = {"per_seed": dict(zip(map(str, ss), g)), "mean": float(np.mean(g)), "every_seed_positive": all(x > 0 for x in g),
                          "strong": bool(np.mean(g) >= TAU - EPS and all(x > 0 for x in g))}

    def best(a, k):
        lead = max(mu[m][k] - mu[a][k] for m in modes if m != a)
        return {"mode": a, "largest_lead_of_another_mode": float(lead), "best": bool(lead < TAU - EPS)}
    out["best"] = {k: best(a, k) for k, a in (("pass1", pos), ("pass10", neg)) if k in metrics}
    g = out["gaps"]
    out["H1"] = bool(all(k in g and g[k]["strong"] and out["best"][k]["best"] for k in ("pass1", "pass10")))
    out["H2_budget"] = bool("pass10_4L" in g and g["pass10_4L"]["strong"])
    if all(k in metrics for k in STEP_TWO):
        top = {k: max(mu[m][k] for m in modes) for k in STEP_TWO}
        out["step_two"] = {m: {"shortfall": float(max(top[k] - mu[m][k] for k in STEP_TWO)),
                               "balanced": bool(max(top[k] - mu[m][k] for k in STEP_TWO) <= DELTA + EPS)} for m in modes}
    return out


def combine(verdicts):
    """verdicts {model: model_verdict(...)} -> H1, H2, H3 and step two across models."""
    names = list(verdicts)
    if not names: raise ValueError("no models")
    v0 = verdicts[names[0]]
    for m in names:
        if (verdicts[m]["modes"], verdicts[m]["positive"], verdicts[m]["negative"]) != (v0["modes"], v0["positive"], v0["negative"]):
            raise ValueError(f"model {m} uses different mode labels or endpoints")
    h1_models = [m for m in names if verdicts[m]["H1"]]
    h1 = len(h1_models) >= 2
    h2_models = [m for m in h1_models if verdicts[m]["H2_budget"]]
    out = {"models": names, "tau": TAU, "delta": DELTA,
           "per_model": {m: {"H1": verdicts[m]["H1"], "H2_budget": verdicts[m]["H2_budget"]} for m in names},
           "H1": {"supported": h1, "models": h1_models, "rule": "H1 pattern in at least two models"},
           "H2": {"verdict": ("supported" if len(h2_models) >= 2 else "sampling-cost trade-off") if h1 else "n/a (H1 not supported)",
                  "models": h2_models, "rule": "H1 and, in at least two models, H1 with a strong pass10_4L gap"},
           "H3": {"supported": len(names) >= 3 and len(h1_models) == len(names), "models": h1_models, "rule": "H1 pattern in all three models"}}
    if all("step_two" in verdicts[m] for m in names):
        pos, neg = v0["positive"], v0["negative"]
        by = {a: {"balanced_in": [m for m in names if verdicts[m]["step_two"][a]["balanced"]],
                  "mean_shortfall": float(np.mean([verdicts[m]["step_two"][a]["shortfall"] for m in names]))} for a in v0["modes"]}
        out["step_two"] = {"binding": h1, "by_mode": by,
                           "winners": sorted([a for a in v0["modes"] if a not in (pos, neg) and len(by[a]["balanced_in"]) >= 2], key=lambda a: by[a]["mean_shortfall"]),
                           "endpoint_best_on_all": [a for a in (pos, neg) if len(by[a]["balanced_in"]) >= 2]}
    return out
