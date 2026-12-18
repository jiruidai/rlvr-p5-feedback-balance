"""Response-bank metrics for the LLM evaluation: Pass@k with no budget and within a token budget, difficulty
groups and per-problem transitions. Pass@k, per-prompt summaries and the paired bootstrap are reused from
src.eval_metrics unchanged.

A bank record has the fields summarize_records expects: prompt_id, sample_index, text,
parsed_answer, reward (0/1), completion_tokens (end token included), termination ('stop'|'cap').
scripts/generate_bank.py also writes seed, stop_token and format (open-r1's format reward of a
finished response, else None).
"""
import collections, json, math, zlib

import numpy as np

from src.eval_metrics import paired_prompt_bootstrap, summarize_records  # noqa: F401 (re-exported)

KS = (1, 5, 10)  # Pass@1 (sharpness), Pass@5 and Pass@10 (coverage), as in the proposal
MULTIPLES = (1, 4, 8)  # token budgets B = m*L; 4L is the proposal's budget (H2), 1L and 8L bracket it
BUDGETS = (None,) + MULTIPLES  # None: no budget, the plain Pass@k


def metric(k, m=None):
    """Column of Pass@k with no budget (pass10) or within m caps of generated tokens (pass10_4L)."""
    return f"pass{k}" + (f"_{m}L" if m else "")


RESULTS = tuple(metric(k, m) for m in BUDGETS for k in KS)  # the reported numbers, budget by budget


def read_bank(path):
    with open(path, encoding="utf-8") as f: return [json.loads(l) for l in f if l.strip()]


def group_by_prompt(records):
    banks = collections.defaultdict(list)
    for r in records: banks[str(r["prompt_id"])].append(r)
    return {k: sorted(v, key=lambda r: r["sample_index"]) for k, v in banks.items()}


def cost(r, cap):
    """Tokens a response is charged: its generated tokens, or the cap when it was cut there."""
    c = cap if r["termination"] == "cap" else r["completion_tokens"]
    if c > cap: raise ValueError(f"completion_tokens {c} exceeds the cap {cap}")
    return c


def verified(r): return r["termination"] == "stop" and int(r["reward"]) == 1


def budgeted_success(bank, budget, cap):
    """The midterm rule for one sequence of attempts, 1 if solved. Responses are consumed in order; each
    costs its generated tokens (prompt excluded) and an unfinished one costs the cap. An attempt that
    would exceed the remaining budget is cut there, charged the remainder and counts as unsuccessful.
    A problem is solved only when a complete, verified response fits within the budget; an exact fit
    counts. bank[:k] allows at most k attempts."""
    left = budget
    for r in bank:
        c = cost(r, cap)
        if c > left: return 0
        left -= c
        if verified(r): return 1
    return 0


def budgeted_pass_at_k(bank, ks, budgets, cap):
    """{(k, B): the chance that a verified answer arrives within the first k attempts and B generated tokens}:
    budgeted_success on the first k responses, averaged exactly over every order of the bank.

    The n responses are iid draws, so every order is an equally valid sequence of attempts, and for k <= n
    the mean over orders is an unbiased estimate (with an unlimited budget it is the unbiased Pass@k). A
    problem is solved iff the first verified response v comes at attempt j + 1 <= k and v and the j
    failures T before it cost at most B. That has probability j!/(n)_{j+1} for each v and j-subset T of
    the failures:
        P(k, B) = sum_{j<k} j!/(n)_{j+1} * sum_v #{T : |T| = j, cost(T) + cost(v) <= B}.
    The subset counts come from a knapsack table over (subset size, total cost)."""
    if max(ks) > len(bank): raise ValueError(f"pass@{max(ks)} needs at least {max(ks)} responses, the bank has {len(bank)}")
    costs, ok = [cost(r, cap) for r in bank], [verified(r) for r in bank]
    v = np.array([c for c, s in zip(costs, ok) if s], dtype=np.int64)
    fail = [c for c, s in zip(costs, ok) if not s]
    if not len(v): return {(k, b): 0.0 for k in ks for b in budgets}
    n, top, rows = len(bank), max(budgets), min(max(ks), len(fail) + 1)
    N = np.zeros((rows, top + 1)); N[0, 0] = 1  # N[j, x]: j-subsets of the failures that cost exactly x, j < max(ks)
    for c in fail:
        if c <= top: N[1:, c:] = N[1:, c:] + N[:-1, :top + 1 - c]
    W = np.cumsum(N, 1) * np.array([math.factorial(j) / math.perm(n, j + 1) for j in range(rows)])[:, None]
    out = {}
    for k in ks:
        G = W[:k].sum(0)
        for b in budgets: out[k, b] = min(1.0, float(G[b - v[v <= b]].sum()))  # min: rounding can give 1 + 2e-16
    return out


def budget_table(records, cap, ks=KS, multiples=MULTIPLES):
    """Per problem, pass{k}_{m}L for every k and budget m*cap (budgeted_pass_at_k)."""
    rows = []
    for pid, bank in sorted(group_by_prompt(records).items()):
        p = budgeted_pass_at_k(bank, ks, [m * cap for m in multiples], cap)
        rows.append({"prompt_id": pid, **{metric(k, m): p[k, m * cap] for m in multiples for k in ks}})
    return rows


def summarize_single(records):
    """summarize_records for banks with one response per problem (the GSM8K transfer check), where its
    answer-diversity statistics are undefined: the same per-problem fields without those."""
    rows = []
    for pid, bank in sorted(group_by_prompt(records).items()):
        if len(bank) != 1: raise ValueError("Use the same sample count for every prompt")
        r = bank[0]
        rows.append({"prompt_id": pid, "n": 1, "correct": int(r["reward"]), "pass1": float(r["reward"]), "unparsed_rate": float(r["parsed_answer"] is None),
                     "mean_tokens": float(r["completion_tokens"]), "capped_rate": float(r["termination"] == "cap")})
    agg = {k: float(np.mean([x[k] for x in rows])) for k in ("pass1", "unparsed_rate", "mean_tokens", "capped_rate")}
    agg.update(prompts=len(rows), responses=len(records), responses_per_prompt=1, generated_tokens=sum(r["completion_tokens"] for r in records))
    return rows, agg


def bank_summary(records, cap, ks=KS, multiples=MULTIPLES):
    """summarize_records rows/aggregate (plain Pass@k) extended with Pass@k within each budget (budget_table)
    and, when the records carry them, format_rate (the share of finished responses in open-r1's format) and
    stop_token_rate (the share of finished responses that end on a stop token). A bank with one response
    per problem (the GSM8K transfer check) gets summarize_single: Pass@1 with no budget only."""
    single = all(len(v) == 1 for v in group_by_prompt(records).values())
    rows, agg = summarize_single(records) if single else summarize_records(records, ks=ks)
    if multiples and not single:
        extra = {r["prompt_id"]: r for r in budget_table(records, cap, ks, multiples)}
        for r in rows: r.update({k: v for k, v in extra[r["prompt_id"]].items() if k != "prompt_id"})
        for k in [metric(k, m) for m in multiples for k in ks]: agg[k] = float(np.mean([r[k] for r in rows]))
    fmt = [r["format"] for r in records if r.get("format") is not None]
    if fmt: agg["format_rate"] = float(np.mean(fmt))
    fin = [r for r in records if r["termination"] == "stop" and "stop_token" in r]  # chat banks: 1.0 when token_ids keep the stop token
    if fin: agg["stop_token_rate"] = float(np.mean([r["stop_token"] is not None for r in fin]))
    return rows, agg


def mean_rows(row_sets, keys):
    """Per-problem means of `keys` over banks of the same problems, e.g. the seeds of one condition.
    'n' must agree, so a mean 'correct' keeps correct/n the seed-mean success rate."""
    by = [{r["prompt_id"]: r for r in rows} for rows in row_sets]
    if not by or any(set(b) != set(by[0]) for b in by): raise ValueError("banks cover different problems")
    out = []
    for pid in sorted(by[0]):
        if len({b[pid]["n"] for b in by}) != 1: raise ValueError("banks differ in responses per problem")
        out.append({"prompt_id": pid, "n": by[0][pid]["n"], **{k: float(np.mean([b[pid][k] for b in by])) for k in keys if k != "n"}})
    return out


BUCKETS = ("never", "sometimes", "usually")


def difficulty_buckets(grouping_rows):
    """Proposal grouping by how often the starting model solved a problem in its baseline bank:
    never (0 of n), sometimes (1 to n/2), usually (more than half). When the rows are those of the
    'before' bank itself, part of the change at the group edges is regression to the mean."""
    return {r["prompt_id"]: "never" if r["correct"] == 0 else "sometimes" if 2 * r["correct"] <= r["n"] else "usually"
            for r in grouping_rows}


def problem_transitions(before_rows, after_rows, buckets=None):
    """Per-problem success-rate change (correct/n) from `before` to `after`, and a summary per
    difficulty bucket: mean before/after/change, problems gained (0 -> >0) and lost (>0 -> 0)."""
    b, a = {r["prompt_id"]: r for r in before_rows}, {r["prompt_id"]: r for r in after_rows}
    if set(a) != set(b): raise ValueError("before and after cover different problems")
    per = []
    for pid in sorted(b):
        pb, pa = b[pid]["correct"] / b[pid]["n"], a[pid]["correct"] / a[pid]["n"]
        per.append({"prompt_id": pid, "bucket": (buckets or {}).get(pid), "before": pb, "after": pa,
                    "delta": pa - pb, "gained": pb == 0 < pa, "lost": pa == 0 < pb})
    summary = {}
    for name in ("all",) + (BUCKETS if buckets else ()):
        sel = [p for p in per if name == "all" or p["bucket"] == name]
        if sel: summary[name] = {"problems": len(sel), **{f"mean_{k}": float(np.mean([p[k] for p in sel])) for k in ("before", "after", "delta")},
                                 "gained": sum(p["gained"] for p in sel), "lost": sum(p["lost"] for p in sel)}
    return per, summary


def outcome(r):
    """'cap' (cut at the cap), else 'correct' or 'wrong' (a finished response by its reward)."""
    return "cap" if r["termination"] == "cap" else "correct" if int(r["reward"]) == 1 else "wrong"


def looping(text, tail=3000, ratio=0.1):
    """True when the response ends in a repetition loop: its last `tail` characters compress below `ratio` of their size."""
    t = (text or "")[-tail:].encode("utf-8"); return len(t) > 0 and len(zlib.compress(t)) < ratio * len(t)


def decompose(before, after):
    """Mean Pass@1 change split into finishing and accuracy. Per problem f = finished/n and a = correct/finished (a side
    with nothing finished takes the other side's a, 0 if both): the change is exactly df*abar + fbar*da.
    Rows: prompt_id, n, finished, correct. Returns {delta, finishing, accuracy}, finishing + accuracy = delta."""
    b, a = {r["prompt_id"]: r for r in before}, {r["prompt_id"]: r for r in after}
    if set(a) != set(b): raise ValueError("before and after cover different problems")
    d, fi, ac = [], [], []
    for p in b:
        x, y = b[p], a[p]; fx, fy = x["finished"] / x["n"], y["finished"] / y["n"]
        ax = x["correct"] / x["finished"] if x["finished"] else None; ay = y["correct"] / y["finished"] if y["finished"] else None
        ax, ay = (ay if ax is None else ax), (ax if ay is None else ay); ax, ay = (0.0 if ax is None else ax), (0.0 if ay is None else ay)
        d.append(y["correct"] / y["n"] - x["correct"] / x["n"]); fi.append((fy - fx) * (ax + ay) / 2); ac.append((fx + fy) / 2 * (ay - ax))
    return {"delta": float(np.mean(d)), "finishing": float(np.mean(fi)), "accuracy": float(np.mean(ac))}
