"""Figures of the final presentation. It reads the scores (scripts/score_banks.py)
and the scores by difficulty level (scripts/level_scores.py), never the banks.

  python scripts/make_figures.py --out results/figures

The folder holds only these figures and is rewritten on every run. Each PNG is saved at the size it has on the
slide (inches, 200 dpi), so a font size here is the font size the audience sees.
  a_step       expected push on a problem's success logit against its success rate p, one line per weight
               (not on a slide at present: the deck shows two worked cases instead)
  b_alpha      Pass@1/5/10 of the five weights on Qwen2.5-1.5B, with the SFT model as a line
  c_budget     the best weight (alpha 0.25) under a token budget: Pass@1/5/10 within 1L, 4L, 8L and with none
  e_levels     the same model by MATH-500 difficulty level (scripts/level_scores.py): Pass@1/5/10
  f_scale      SFT -> alpha 0.25 at 0.5B, 1.5B and 3B: Pass@1 on MATH-500 and on GSM8K
  g_scale_levels  the three sizes by MATH-500 difficulty level: Pass@1 of SFT and of alpha 0.25
  h_math       Qwen2.5-Math-1.5B (zero-shot, not trained here) next to the core model's SFT and alpha 0.25 runs
  eq_*         the formulas: GRPO's advantage, the feedback weight, the format term (two formulas)
Colours: the weights 1 ... 0.25 are one blue ramp (darker = more weight on penalties), penalty-only is orange, SFT is
grey, Qwen2.5-Math-1.5B is yellow. All were checked with the dataviz palette validator.
"""
import argparse, csv, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch

from scripts.analyze_banks import read_scores

INK, INK2, GRID, AXIS, NAVY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#002C71"
ALPHAS = ("a1.0", "a0.75", "a0.5", "a0.25", "a0.0")  # reward-only ... penalty-only
COL = {"a1.0": "#6aabf1", "a0.75": "#338ced", "a0.5": "#0071CE", "a0.25": "#002C71", "a0.0": "#f47230", "sft": "#8c8c8c", "math": "#f2a600"}
SIZES = (("qwen2.5-0.5b", "0.5B"), ("qwen2.5-1.5b", "1.5B"), ("qwen2.5-3b", "3B"))
CORE, MATH, BEST, G = "qwen2.5-1.5b", "qwen2.5-math-1.5b", "a0.25", 8
R = 0.042  # 4 px corner, inches

plt.rcParams.update({"font.family": ["Tahoma", "DejaVu Sans"], "font.size": 13, "text.color": INK, "axes.labelcolor": INK2,
                     "axes.edgecolor": AXIS, "axes.linewidth": 1, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.axisbelow": True,
                     "grid.color": GRID, "grid.linewidth": 1, "legend.frameon": False, "legend.fontsize": 12, "mathtext.fontset": "stix",
                     "figure.dpi": 200, "savefig.dpi": 200})


def name(c): return "SFT" if c == "sft" else rf"$\alpha$ = {c[1:]}"  # mathtext: Tahoma's alpha reads as a Latin a


def read_csv(p):
    num = lambda v: v if v == "" else float(v) if v.replace(".", "", 1).replace("-", "", 1).replace("e", "", 1).isdigit() else v
    with open(p, encoding="utf-8") as f: return [{k: num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def boot(v, reps=2000, seed=2026):
    """Mean of the per-problem values and its 95% interval over resampled problems."""
    v = np.asarray(v, float); m = v[np.random.default_rng(seed).integers(0, len(v), (reps, len(v)))].mean(1)
    return float(v.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def scale(ax):
    """Inches per data unit along x and y (the layout and the limits must be final)."""
    b, (w, h) = ax.get_position(), ax.figure.get_size_inches(); (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    return b.width * w / abs(x1 - x0), b.height * h / abs(y1 - y0)


def block(ax, x, y, w, h, color, **kw):
    """A filled box with 4 px corners; the part outside the axes is clipped, which leaves a bar square at its baseline."""
    sx, sy = scale(ax)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={min(R / sx, w / 2, h * sy / sx / 2)}",
                                mutation_aspect=sx / sy, fc=color, ec="none", lw=0, **kw))


def dot(ax, x, y, color, **kw): ax.plot([x], [y], "o", ms=11, mfc=color, mec="white", mew=2, zorder=4, **kw)  # 2 px surface ring


def step_factor(alpha, p):
    """Expected GRPO step on the success logit of a problem with success rate p under the weight alpha: with on-policy
    groups of G and sequence-level scores the update is c_G(p) [alpha/p + (1-alpha)/(1-p)] grad p, and for one logit
    grad p = p(1-p). c_G(p) averages the group-normalised advantage over the number of correct responses."""
    c = 2 / G * sum(math.comb(G, k) * p ** k * (1 - p) ** (G - k) * math.sqrt((G - 1) * k * (G - k) / G) for k in range(1, G))
    return c * (alpha * (1 - p) + (1 - alpha) * p)


def fig_step(out):
    fig, ax = plt.subplots(figsize=(6.6, 4.2)); fig.subplots_adjust(left=0.13, right=0.97, bottom=0.17, top=0.86)
    p, lab = np.linspace(0.001, 0.999, 400), {"a1.0": r"$\alpha$ = 1, reward-only", "a0.0": r"$\alpha$ = 0, penalty-only"}
    for c in ALPHAS: ax.plot(p, step_factor(float(c[1:]), p), color=COL[c], lw=2.4, solid_capstyle="round", label=lab.get(c, c[1:]))
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.6); ax.set_yticks([0, 0.2, 0.4, 0.6]); ax.grid(axis="y")
    ax.set_xlabel("hard   ←   success rate p of the problem   →   easy"); ax.set_ylabel("expected size of the update")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=5, handlelength=1.1, columnspacing=0.9, handletextpad=0.4, fontsize=11.5, bbox_to_anchor=(0.55, 1.0))
    fig.savefig(out / "a_step.png"); plt.close(fig)


def fig_bars(out, banks, stem, cols, ylabel):
    """One panel per metric (column of the scores, title): a bar per weight with its 95% interval, the SFT model as a line."""
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.0), sharey=True); fig.subplots_adjust(left=0.06, right=0.99, bottom=0.26, top=0.9, wspace=0.08)
    for ax, (k, title) in zip(axes, cols):
        ax.set_xlim(-0.6, 4.6); ax.set_ylim(0, 95); ax.set_yticks([0, 20, 40, 60, 80]); ax.grid(axis="y")
        sx, sy = scale(ax); w = 0.26 / sx
        s = 100 * banks["sft"]["agg"][k]; ax.axhline(s, color=COL["sft"], lw=1.6, zorder=1)
        ax.text(4.55, s + 1.6, f"SFT {s:.1f}", ha="right", va="bottom", fontsize=12, color=INK2)
        for i, c in enumerate(ALPHAS):
            m, lo, hi = (100 * x for x in boot([r[k] for r in banks[c + "@s1"]["rows"]]))
            if m > 0:
                block(ax, i - w / 2, -3 * R / sy, w, m + 3 * R / sy, COL[c], zorder=2)
                ax.errorbar([i], [m], yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=1.2, capsize=3, zorder=3)
            ax.text(i, (hi if m > 0 else 0) + 1.6, f"{m:.1f}" if m > 0 else "0", ha="center", va="bottom", fontsize=12.5)
        ax.set_xticks(range(5)); ax.set_xticklabels(["1.0\nreward-only", "0.75", "0.5", "0.25", "0.0\npenalty-only"]); ax.tick_params(length=0)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=14, color=NAVY)
    axes[0].set_ylabel(ylabel); axes[1].set_xlabel(r"feedback weight $\alpha$")
    fig.savefig(out / f"{stem}.png"); plt.close(fig)


def fig_alpha(out, banks): fig_bars(out, banks, "b_alpha", [(f"pass{k}", f"Pass@{k}") for k in (1, 5, 10)], "% of MATH-500 problems")


def fig_budget(out, banks, cap):
    """The best weight under a token budget per problem: Pass@1/5/10 within 1, 4 and 8 response caps and with no budget."""
    rows, cols = banks[BEST + "@s1"]["rows"], [(f"_{m}L", f"{m}L\n{m * cap:,}") for m in (1, 4, 8)] + [("", "no\nbudget")]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.0), sharey=True); fig.subplots_adjust(left=0.06, right=0.99, bottom=0.26, top=0.9, wspace=0.08)
    for ax, k in zip(axes, (1, 5, 10)):
        ax.set_xlim(-0.6, 3.6); ax.set_ylim(0, 95); ax.set_yticks([0, 20, 40, 60, 80]); ax.grid(axis="y")
        sx, sy = scale(ax); w = 0.42 / sx
        for i, (suffix, _) in enumerate(cols):
            m, lo, hi = (100 * x for x in boot([r[f"pass{k}{suffix}"] for r in rows]))
            block(ax, i - w / 2, -3 * R / sy, w, m + 3 * R / sy, COL[BEST], zorder=2)
            ax.errorbar([i], [m], yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=1.2, capsize=3, zorder=3)
            ax.text(i, hi + 1.6, f"{m:.1f}", ha="center", va="bottom", fontsize=12.5)
        ax.set_xticks(range(4)); ax.set_xticklabels([c[1] for c in cols]); ax.tick_params(length=0)
        ax.set_title(f"Pass@{k}", loc="left", fontweight="bold", fontsize=14, color=NAVY)
    axes[0].set_ylabel("% of MATH-500 problems"); axes[1].set_xlabel("token budget per problem, in tokens")
    fig.legend(handles=[Patch(fc=COL[BEST], label=f"after GRPO, {name(BEST)}")], loc="upper right", bbox_to_anchor=(0.99, 1.0), handlelength=0.9, handleheight=0.9, handletextpad=0.5)
    fig.savefig(out / "c_budget.png"); plt.close(fig)


def fig_math(out, scores):
    """The core model before and after RL next to Qwen2.5-Math-1.5B (zero-shot, same prompt and decoding)."""
    who = ((MATH, "base", "math", "Qwen2.5-Math-1.5B"), (CORE, "sft", "sft", "ours: SFT"), (CORE, BEST + "@s1", BEST, f"ours: SFT + GRPO, {name(BEST)}"))
    groups = (("MATH-500\nPass@1", "math500", "pass1"), ("MATH-500\nPass@10", "math500", "pass10"), ("GSM8K\nPass@1", "gsm8k", "pass1"))
    fig, ax = plt.subplots(figsize=(7.3, 4.0)); fig.subplots_adjust(left=0.1, right=0.99, bottom=0.16, top=0.8)
    ax.set_xlim(-0.55, 2.55); ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100]); ax.grid(axis="y"); ax.tick_params(length=0)
    sx, sy = scale(ax); w, gap = 0.5 / sx, 0.07 / sx
    for g, (_, data, k) in enumerate(groups):
        for j, (model, label, c, _) in enumerate(who):
            m, lo, hi = (100 * x for x in boot([r[k] for r in read_scores(scores / model / data)[label]["rows"]])); x = g + (j - 1) * (w + gap)
            block(ax, x - w / 2, -3 * R / sy, w, m + 3 * R / sy, COL[c], zorder=2)
            ax.errorbar([x], [m], yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=1.2, capsize=3, zorder=3)
            ax.text(x, hi + 1.6, f"{m:.1f}", ha="center", va="bottom", fontsize=12.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups], fontsize=13, color=INK); ax.set_ylabel("% of the problems")
    fig.legend(handles=[Patch(fc=COL[c], label=l) for _, _, c, l in who], loc="upper left", ncol=3, bbox_to_anchor=(0.02, 1.0), handlelength=0.9, handleheight=0.9, columnspacing=1.0, handletextpad=0.5)
    fig.savefig(out / "h_math.png"); plt.close(fig)


def level_axis(ax, title):
    ax.set_xlim(0.7, 5.3); ax.set_ylim(0, 100); ax.set_xticks(range(1, 6)); ax.set_yticks([0, 25, 50, 75, 100]); ax.grid(axis="y"); ax.tick_params(length=0)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=14, color=NAVY)


def level_line(ax, lv, model, c, key):
    ax.plot(range(1, 6), [100 * lv[model, c, l][key] for l in range(1, 6)], color=COL[c], lw=2.4, marker="o", ms=8, mec="white", mew=1.5, solid_capstyle="round",
            label=name(c), zorder=2 if c == "sft" else 3)


def fig_levels(out, lv):
    """The core model by MATH-500 difficulty level: Pass@1/5/10 of SFT and the four weights that train (penalty-only is 0 everywhere)."""
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.0), sharey=True); fig.subplots_adjust(left=0.06, right=0.99, bottom=0.17, top=0.76, wspace=0.08)
    for ax, k in zip(axes, (1, 5, 10)):
        level_axis(ax, f"Pass@{k}")
        for c in ("sft",) + ALPHAS[:4]: level_line(ax, lv, CORE, c, f"pass{k}")
    axes[0].set_ylabel("% of the level's problems"); axes[1].set_xlabel("MATH-500 difficulty level (1 = easiest, 5 = hardest)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=5, bbox_to_anchor=(0.05, 1.0), handlelength=1.2, columnspacing=1.4, handletextpad=0.4)
    fig.savefig(out / "e_levels.png"); plt.close(fig)


def fig_scale_levels(out, lv):
    """Each model size by MATH-500 difficulty level: Pass@1 of its SFT model and of its alpha 0.25 run."""
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9), sharey=True); fig.subplots_adjust(left=0.06, right=0.99, bottom=0.18, top=0.76, wspace=0.08)
    for ax, (m, size) in zip(axes, SIZES):
        level_axis(ax, f"Qwen2.5-{size}")
        for c in ("sft", BEST): level_line(ax, lv, m, c, "pass1")
    axes[0].set_ylabel("Pass@1 (%)"); axes[1].set_xlabel("MATH-500 difficulty level (1 = easiest, 5 = hardest)")
    fig.legend(handles=[Line2D([], [], marker="o", ms=9, lw=2.4, color=COL[c], label=l) for c, l in (("sft", "SFT"), (BEST, f"after GRPO, {name(BEST)}"))],
               loc="upper left", ncol=2, bbox_to_anchor=(0.05, 1.0), handletextpad=0.4, columnspacing=1.4)
    fig.savefig(out / "g_scale_levels.png"); plt.close(fig)


def fig_scale(out, scores):
    val = lambda m, d, c: 100 * read_scores(scores / m / d)[c]["agg"]["pass1"]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.8), sharey=True); fig.subplots_adjust(left=0.065, right=0.985, bottom=0.12, top=0.78, wspace=0.07)
    for ax, (title, data) in zip(axes, (("MATH-500, Pass@1 (%)", "math500"), ("GSM8K, Pass@1 (%)", "gsm8k"))):
        ax.set_xlim(-4, 104); ax.set_ylim(-0.6, 2.6); ax.set_xticks(np.linspace(0, 100, 5)); ax.grid(axis="x"); ax.spines["left"].set_visible(False); ax.tick_params(length=0)
        for j, (m, _) in enumerate(SIZES):
            y, a, z = 2 - j, val(m, data, "sft"), val(m, data, BEST + "@s1")
            ax.plot([a, z], [y, y], color=AXIS, lw=2.4, solid_capstyle="round", zorder=2); dot(ax, a, y, COL["sft"]); dot(ax, z, y, COL[BEST])
            ax.text(a, y - 0.22, f"{a:.1f}", ha="center", va="top", fontsize=12, color=INK2); ax.text(z, y + 0.22, f"{z:.1f}", ha="center", va="bottom", fontsize=12.5)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=14, color=NAVY)
    axes[0].set_yticks([2, 1, 0]); axes[0].set_yticklabels([s for _, s in SIZES], fontsize=14, color=INK)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=10, color=COL[c], label=l) for c, l in (("sft", "SFT"), (BEST, f"after GRPO, {name(BEST)}"))],
               loc="upper left", ncol=2, bbox_to_anchor=(0.055, 1.0), handletextpad=0.2, columnspacing=1.4)
    fig.savefig(out / "f_scale.png"); plt.close(fig)


def equation(out, stem, tex, size=30):
    fig = plt.figure(figsize=(0.1, 0.1)); fig.text(0, 0, tex, fontsize=size, color=NAVY)
    fig.savefig(out / f"{stem}.png", bbox_inches="tight", pad_inches=0.06, transparent=True, dpi=300); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default="results/scores"); ap.add_argument("--analysis", default="results/analysis"); ap.add_argument("--out", default="results/figures")
    a = ap.parse_args(argv)
    scores, an, out = Path(a.scores), Path(a.analysis), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    core, cap = read_scores(scores / CORE / "math500"), json.loads((ROOT / "configs/llm/data.json").read_text(encoding="utf-8"))["max_response_tokens"]
    lv = {(r["model"], r["label"], int(r["level"])): r for r in read_csv(an / "levels" / "by_level.csv")}
    fig_step(out); fig_alpha(out, core); fig_budget(out, core, cap); fig_levels(out, lv); fig_scale(out, scores); fig_scale_levels(out, lv); fig_math(out, scores)
    equation(out, "eq_adv", r"$\hat{A}_i \;=\; \frac{r_i-\mathrm{mean}(r)}{\mathrm{std}(r)+\varepsilon}$")
    equation(out, "eq_weight", r"$\tilde{A}_i \;=\; 2\,\left[\,\alpha\, r_i + (1-\alpha)\,(1-r_i)\,\right]\,\hat{A}_i$")
    equation(out, "eq_total", r"$A_i \;=\; \tilde{A}_i + \beta\,\Phi_i$"); equation(out, "eq_phi", r"$\Phi_i \;=\; f_i-\mathrm{mean}(f)$")
    print("\n".join(str(p) for p in sorted(out.glob("*.png"))))


if __name__ == "__main__": main()
