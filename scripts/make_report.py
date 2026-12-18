"""Figures, tables and the results file of the final report. It reads the scores and the analysis files, never the banks.

  python scripts/make_report.py --out ../Final_Report_overleaf --results results/results.csv

--out gets figures/*.pdf and tables/*.tex, which main.tex includes; both folders are rewritten on every run and main.tex
is never touched. --results gets one row per model, data set, condition and metric: every score of the report in one file.
Beside it, report_numbers.json has the other numbers quoted in the text: paired differences, splits and counts.
  fig_weight   what the weight does to a hard and an easy group of 8 (llm.feedback_advantages, no data)
  fig_alpha    Pass@1/5/10 of the five weights on Qwen2.5-1.5B, with the SFT model as a line
  fig_levels   the same model by MATH-500 difficulty level
  fig_budget   alpha 0.25 under a token budget per problem
  fig_scale    the three model sizes by difficulty level: Pass@1 of SFT and of alpha 0.25
  finite, outcomes, problems, scale   the four tables
Figures are drawn at the width of the NeurIPS text block (5.5 in), so a font size here is the size on the page.
"""
import argparse, csv, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from llm.bank_metrics import decompose
from llm.feedback_advantages import group_advantages, polarity_weights
from scripts.analyze_banks import read_scores
from scripts.make_figures import ALPHAS, AXIS, BEST, COL, CORE, GRID, INK, INK2, SIZES, boot, read_csv
from src.feedback_lab import exact_moments, optimal_mixture

W, G, CAP = 5.5, 8, 3072
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.titlesize": 8.5,
                     "axes.labelsize": 8, "legend.fontsize": 7.5, "axes.linewidth": 0.7, "grid.linewidth": 0.6, "pdf.fonttype": 42, "mathtext.fontset": "stix"})
NAME = {"sft": "SFT", **{a: rf"$\alpha={a[1:].removesuffix('.0')}$" for a in ALPHAS}}
MARK = {"sft": ("o", 0), "a1.0": ("s", -0.12), "a0.75": ("^", -0.04), "a0.5": ("D", 0.04), "a0.25": ("o", 0.12)}  # marker and sideways shift by level: the weights lie close together
run = lambda c: c if c == "sft" else c + "@s1"
pct = lambda x: f"{100 * x:.1f}"


def save(fig, out, name): fig.savefig(out / f"{name}.pdf"); plt.close(fig)


def panels(n, h, **kw):
    fig, axes = plt.subplots(1, n, figsize=(W, h), sharey=True); fig.subplots_adjust(**{"left": 0.085, "right": 0.995, "wspace": 0.08, **kw})
    for ax in axes: ax.grid(axis="y"); ax.tick_params(length=0)
    return fig, axes


def fig_weight(out):
    """Two groups of 8 (1 and 7 correct) under the five weights: the advantages, and the size of the update on the problem's
    success logit, sum_i A_i (r_i - k/G), as a share of the largest."""
    fig = plt.figure(figsize=(W, 1.62)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, 1.62); ax.axis("off")
    x0, cw = 1.42, 0.81; push = {}
    for k in (1, 7):
        r = np.array([1.0] * k + [0.0] * (G - k)); adv = group_advantages(r, G)
        for a in ALPHAS: w = adv * polarity_weights(r, float(a[1:])); push[k, a] = (w[0], w[-1], float((w * (r - k / G)).sum()))
    top = max(v[2] for v in push.values())
    for j, a in enumerate(ALPHAS):
        x = x0 + (j + 0.5) * cw; ax.text(x, 1.50, NAME[a], ha="center", va="center", fontsize=8.5)
        ax.text(x, 1.37, {0: "reward-only", 4: "penalty-only"}.get(j, ""), ha="center", va="center", fontsize=7, color=INK2)
    for k, y, t in ((1, 0.70, "Hard problem"), (7, 0.04, "Easy problem")):
        ax.plot([0.02, W - 0.02], [y + 0.60] * 2, color=AXIS, lw=0.6)
        ax.text(0.04, y + 0.49, t, fontsize=8, fontweight="bold", va="center"); ax.text(0.04, y + 0.35, f"{k} of 8 responses correct", fontsize=7, color=INK2, va="center")
        for i in range(G):
            ok = i < k; ax.add_patch(Rectangle((0.04 + 0.155 * i, y + 0.09), 0.135, 0.135, fc="#d5e6f7" if ok else "#f1f1f1", ec=COL["a0.5"] if ok else AXIS, lw=0.6))
            cx, cy, d = 0.04 + 0.155 * i + 0.0675, y + 0.1575, 0.03
            if ok: ax.plot([cx - d, cx - 0.2 * d, cx + d], [cy, cy - 0.8 * d, cy + d], color=COL["a0.25"], lw=1.1)
            else: ax.plot([cx - d, cx + d], [cy - d, cy + d], color=INK2, lw=0.9); ax.plot([cx - d, cx + d], [cy + d, cy - d], color=INK2, lw=0.9)
        for j, a in enumerate(ALPHAS):
            c, i, p = push[k, a]; x = x0 + j * cw + 0.05; s = lambda v: "0" if abs(v) < 1e-9 else f"{v:+.2f}".replace("-", "\N{MINUS SIGN}")
            ax.text(x, y + 0.49, f"correct {s(c)}", fontsize=7, va="center"); ax.text(x, y + 0.36, f"incorrect {s(i)}", fontsize=7, va="center")
            ax.add_patch(Rectangle((x, y + 0.11), 0.44 * p / top, 0.1, fc=COL[a], ec="none")); ax.text(x + 0.44 * p / top + 0.04, y + 0.16, f"{100 * p / top:.0f}%", fontsize=7, va="center")
    save(fig, out, "fig_weight")
    return {k: (v[0], v[1], v[2] / top) for k, v in push.items()}


def bars(ax, vals, colors, width, dy=1.4):
    for i, (v, c) in enumerate(zip(vals, colors)):
        m, lo, hi = (100 * x for x in boot(v))
        if m > 0: ax.bar(i, m, width, color=c, zorder=2); ax.errorbar([i], [m], yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, capthick=0.8, zorder=3)
        ax.text(i, (hi if m > 0 else 0) + dy, f"{m:.1f}" if m > 0 else "0", ha="center", va="bottom", fontsize=7.5)


def fig_alpha(out, banks):
    fig, axes = panels(3, 1.75, bottom=0.23, top=0.88)
    for ax, k in zip(axes, (1, 5, 10)):
        s = 100 * banks["sft"]["agg"][f"pass{k}"]; ax.axhline(s, color=COL["sft"], lw=1.2, zorder=1); ax.text(4, s + 1.2, f"SFT\n{s:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK2, linespacing=1.05, bbox=dict(fc="white", ec="none", pad=0.6))
        bars(ax, [[r[f"pass{k}"] for r in banks[run(a)]["rows"]] for a in ALPHAS], [COL[a] for a in ALPHAS], 0.56)
        ax.set_xlim(-0.55, 4.55); ax.set_ylim(0, 92); ax.set_yticks([0, 20, 40, 60, 80]); ax.set_xticks(range(5)); ax.set_xticklabels(["1", "0.75", "0.5", "0.25", "0"]); ax.set_title(f"Pass@{k}", loc="left", fontweight="bold")
    axes[0].set_ylabel("% of problems"); axes[1].set_xlabel(r"feedback weight $\alpha$  (1 = reward-only, 0 = penalty-only)")
    save(fig, out, "fig_alpha")


def fig_budget(out, banks):
    cols = [(f"_{m}L", f"{m}L") for m in (1, 4, 8)] + [("", "none")]
    fig, axes = panels(3, 1.55, bottom=0.255, top=0.865)
    for ax, k in zip(axes, (1, 5, 10)):
        bars(ax, [[r[f"pass{k}{c}"] for r in banks[run(BEST)]["rows"]] for c, _ in cols], [COL[BEST]] * 4, 0.5)
        ax.set_xlim(-0.6, 3.6); ax.set_ylim(0, 92); ax.set_yticks([0, 20, 40, 60, 80]); ax.set_xticks(range(4)); ax.set_xticklabels([c[1] for c in cols]); ax.set_title(f"Pass@{k}", loc="left", fontweight="bold")
    axes[0].set_ylabel("% of problems"); axes[1].set_xlabel(f"token budget per problem  (L = {CAP:,} tokens)")
    save(fig, out, "fig_budget")


def level_panels(out, name, h, series, titles, ylabel):
    """One panel per title; series[i] = [(condition, five values in %)]."""
    fig, axes = panels(3, h, bottom=0.225, top=0.765)
    for ax, t, lines in zip(axes, titles, series):
        shift = len(lines) > 2
        for c, v in lines: ax.plot([l + MARK[c][1] * shift for l in range(1, 6)], v, color=COL[c], lw=1.2, marker=MARK[c][0], ms=4, mec="white", mew=0.5, clip_on=False, zorder=3 if c == "sft" else 4)
        ax.set_xlim(0.75, 5.25); ax.set_ylim(0, 103); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_xticks(range(1, 6)); ax.set_title(t, loc="left", fontweight="bold")
    axes[0].set_ylabel(ylabel); axes[1].set_xlabel("MATH-500 difficulty level  (1 = easiest, 5 = hardest)"); cs = [c for c, _ in series[0]]
    fig.legend(handles=[Line2D([], [], color=COL[c], lw=1.2, marker=MARK[c][0], ms=4, mec="white", mew=0.5, label=NAME[c]) for c in cs], loc="upper left", ncol=len(cs), bbox_to_anchor=(0.07, 1.02), handlelength=1.6, columnspacing=1.4, handletextpad=0.5)
    save(fig, out, name)


def table(out, name, spec, head, rows):
    """rows: lists of cells, or None for a rule."""
    body = "\n".join(r"\midrule" if r is None else " & ".join(r) + r" \\" for r in rows)
    (out / f"{name}.tex").write_text(f"% written by scripts/make_report.py\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n", encoding="utf-8", newline="\n")


def numbers(banks, oc, pp, lv, level):
    """The numbers of the text that no table holds, in percent or points; a difference is [mean, low, high] of a paired bootstrap."""
    col = lambda m, d, c, k: {str(r["prompt_id"]): r[k] for r in banks[m, d][run(c)]["rows"]}
    def diff(m, d, a, b, k):
        x, y = col(m, d, a, k), col(m, d, b, k); return [round(100 * v, 1) for v in boot([y[i] - x[i] for i in x], 10000)]
    points = lambda d: {k: round(100 * v, 1) for k, v in d.items()}; M = "math500"; out = {"alpha 0.25 minus alpha 1, 1.5B": {}}
    for d, k in [(M, k + b) for b in ("", "_1L", "_4L") for k in ("pass1", "pass5", "pass10")] + [("gsm8k", "pass1")]: out["alpha 0.25 minus alpha 1, 1.5B"][f"{d} {k}"] = diff(CORE, d, "a1.0", BEST, k)
    out["alpha 0.25 minus SFT, pass1"] = {f"{m} {d}": diff(m, d, "sft", BEST, "pass1") for m, _ in SIZES for d in (M, "gsm8k")}
    out["split of the pass1 change"] = {"1.5B, alpha 1 to 0.25": points(decompose(pp[CORE, M, "a1.0"], pp[CORE, M, BEST]))} | {f"{m}, SFT to 0.25": points(decompose(pp[m, M, "sft"], pp[m, M, BEST])) for m, _ in SIZES}
    agg = {c: core[run(c)]["agg"] for core in [banks[CORE, M]] for c in ALPHAS}; ks = ("pass1", "pass5", "pass10")
    out["largest shortfall from the best weight"] = {c: round(100 * max(max(agg[b][k] for b in ALPHAS) - agg[c][k] for k in ks), 1) for c in ALPHAS}
    def by_level(c, l):
        rs = [r for r in pp[CORE, M, c] if level[str(int(r["prompt_id"]))] == l]; f = sum(r["finished"] for r in rs); return 100 * f / sum(r["n"] for r in rs), 100 * sum(r["correct"] for r in rs) / f
    out["alpha 0.25 minus alpha 1 by level"] = {str(l): dict(zip(("finished", "correct if finished"), (round(x - y, 1) for x, y in zip(by_level(BEST, l), by_level("a1.0", l))))) for l in range(1, 6)}
    a, b = col(CORE, M, "sft", "pass1"), col(CORE, M, BEST, "pass1")
    out["1.5B problems, SFT to 0.25"] = {"higher": sum(b[i] > a[i] for i in a), "lower": sum(b[i] < a[i] for i in a), "never solved by SFT": sum(v == 0 for v in a.values()),
                                         "of these solved after RL": sum(a[i] == 0 < b[i] for i in a), "solved by SFT, not after RL": sum(b[i] == 0 < a[i] for i in a)}
    s = col(SIZES[0][0], M, "sft", "pass1").values(); out["0.5B problems by correct SFT responses of 16"] = {"none": sum(v == 0 for v in s), "at most 2": sum(v <= 2 / 16 for v in s)}
    out["alpha 0.25 minus alpha 1 by level, pass"] = {k: [round(100 * (lv[CORE, BEST, l][k] - lv[CORE, "a1.0", l][k]), 1) for l in range(1, 6)] for k in ks}
    t = oc[CORE, M, BEST]["tokens_mean"]; out["ten responses of alpha 0.25"] = {"tokens": round(10 * t), "in units of L": round(10 * t / CAP, 2)}
    out["alpha 0, share cut and looping"] = {d: [oc[CORE, d, "a0.0"]["cap"], oc[CORE, d, "a0.0"]["loop"]] for d in (M, "gsm8k")}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); ap.add_argument("--results", default="results/results.csv"); a = ap.parse_args()
    out, scores, ana = Path(a.out), ROOT / "results/scores", ROOT / "results/analysis"; figs, tabs = out / "figures", out / "tables"
    for d in (figs, tabs): d.mkdir(parents=True, exist_ok=True)
    banks = {(m, d): read_scores(scores / m / d) for m, _ in SIZES for d in ("math500", "gsm8k")}; core = banks[CORE, "math500"]
    oc = {(r["model"], r["data"], r["label"]): r for r in read_csv(ana / "outcomes/outcomes.csv")}
    pp = {}
    for r in read_csv(ana / "outcomes/per_problem.csv"): pp.setdefault((r["model"], r["data"], r["label"]), []).append(r)
    lv = {(r["model"], r["label"], int(r["level"])): r for r in read_csv(ana / "levels/by_level.csv")}
    level = lambda m, c, k: [100 * lv[m, c, l][f"pass{k}"] for l in range(1, 6)]

    fig_weight(figs); fig_alpha(figs, core); fig_budget(figs, core)
    level_panels(figs, "fig_levels", 1.62, [[(c, level(CORE, c, k)) for c in ("sft",) + ALPHAS[:4]] for k in (1, 5, 10)], [f"Pass@{k}" for k in (1, 5, 10)], "% of problems")
    level_panels(figs, "fig_scale", 1.6, [[(c, level(m, c, 1)) for c in ("sft", BEST)] for m, _ in SIZES], [f"Qwen2.5-{s}" for _, s in SIZES], "Pass@1 (%)")

    q = ((0.1, 0.5, 0.4), (0.8, 0.1, 0.1)); tr = lambda p, w: exact_moments(p, [1, 0, 0], w, G=4)["trace"]
    table(tabs, "finite", "lccccc", r"Response probabilities & $\lambda=0$ & $\lambda=\tfrac12$ & $\lambda=1$ & $\lambda=\lambda^*$ & $\lambda^*$",
          [["$(" + ", ".join(map(str, p)) + ")$"] + [f"{tr(p, w):.5f}" for w in (0, 0.5, 1, optimal_mixture(p, [1, 0, 0]))] + [f"{optimal_mixture(p, [1, 0, 0]):.2f}"] for p in q])

    dec = {c: decompose(pp[CORE, "math500", "sft"], pp[CORE, "math500", c]) for c in ALPHAS}; rows = []
    sgn = lambda v: f"${100 * v:+.1f}$"
    for c in ("sft",) + ALPHAS:
        o, z = oc[CORE, "math500", c], c == "a0.0"
        rows.append([NAME[c]] + [pct(o[k]) for k in ("correct", "wrong", "cap")] + ["n/a" if z else pct(o["acc_finished"]), f"{o['tokens_mean']:,.0f}".replace(",", "{,}")]
                    + (["", ""] if c == "sft" else [sgn(dec[c]["finishing"]), sgn(dec[c]["accuracy"]) if not z else "n/a"]) + [pct(banks[CORE, "gsm8k"][run(c)]["agg"]["pass1"])])
        if c == "sft": rows.append(None)
    table(tabs, "outcomes", "@{}lcccccccc@{}", r" & \multicolumn{3}{c}{Responses (\%)} & Accuracy of & Mean & \multicolumn{2}{c}{Change from SFT} & GSM8K \\" "\n"
          r"\cmidrule(lr){2-4}\cmidrule(lr){7-8}" "\n" r" & correct & wrong & truncated & completed (\%) & tokens & completion & accuracy & Pass@1 (\%)", rows)

    P = {c: {r["prompt_id"]: r["pass1"] for r in core[run(c)]["rows"]} for c in ("sft",) + ALPHAS}; rows = []
    for t, f in (("never (0 of 16)", lambda s: s == 0), ("sometimes (1 to 8)", lambda s: 0 < s <= 0.5), ("usually (9 to 16)", lambda s: s > 0.5)):
        ids = [i for i, s in P["sft"].items() if f(s)]; m, lo, hi = (100 * x for x in boot([P[BEST][i] - P["a1.0"][i] for i in ids], 10000))
        rows.append([t, str(len(ids))] + [pct(np.mean([P[c][i] for i in ids])) for c in ("sft",) + ALPHAS[:4]] + [f"${m:+.1f}$ $[{lo:.1f}, {hi:.1f}]$"])
    table(tabs, "problems", "lccccccc", r" & & & \multicolumn{4}{c}{Feedback weight $\alpha$} & \\" "\n" r"\cmidrule(lr){4-7}" "\n" r"Solved by SFT & Problems & SFT & $1$ & $0.75$ & $0.5$ & $0.25$ & Gain over $\alpha=1$", rows)

    rows = []
    for m, s in SIZES:
        for c in ("sft", BEST):
            g, o = banks[m, "math500"][run(c)]["agg"], oc[m, "math500", c]
            rows.append([f"Qwen2.5-{s}" if c == "sft" else "", NAME[c]] + [pct(g[f"pass{k}"]) for k in (1, 5, 10)] + [pct(o["cap"]), pct(o["loop"]), pct(banks[m, "gsm8k"][run(c)]["agg"]["pass1"])])
        if m != SIZES[-1][0]: rows.append(None)
    table(tabs, "scale", "llcccccc", r" & & \multicolumn{5}{c}{MATH-500} & GSM8K \\" "\n" r"\cmidrule(lr){3-7}\cmidrule(lr){8-8}" "\n" r"Model & Training & Pass@1 & Pass@5 & Pass@10 & truncated & looping & Pass@1", rows)

    res = ROOT / a.results; n = 0
    with open(res, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "data", "condition", "metric", "budget", "value", "ci_low", "ci_high", "problems"])
        for (m, d), b in banks.items():
            for c, v in b.items():
                for k in [k for k in v["agg"] if k.startswith("pass")]:
                    metric, _, bud = k.partition("_"); w.writerow([m, d, c.split("@")[0], metric, bud or "none", *(f"{x:.6f}" for x in boot([r[k] for r in v["rows"]])), len(v["rows"])]); n += 1
                o = oc[m, d, c.split("@")[0]]
                for k in ("cap", "loop", "acc_finished", "tokens_mean"):
                    if o[k] != "": w.writerow([m, d, c.split("@")[0], {"cap": "share_cut", "loop": "share_looping", "acc_finished": "accuracy_of_finished", "tokens_mean": "mean_tokens"}[k], "none", f"{o[k]:.6f}", "", "", len(v["rows"])]); n += 1
    text = numbers(banks, oc, pp, lv, {p: int(r["level"]) for r in read_csv(ana / "levels/difficulty.csv") for p in [str(int(r["prompt_id"]))]})
    (res.parent / "report_numbers.json").write_text(json.dumps(text, indent=1) + "\n", encoding="utf-8")
    print(f"{figs}: {len(list(figs.glob('*.pdf')))} figures; {tabs}: {len(list(tabs.glob('*.tex')))} tables; {res}: {n} rows")


if __name__ == "__main__": main()
