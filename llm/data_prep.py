"""Download the datasets named in the proposal and build the LLM-stage files.

Files written under the data directory (scripts/prepare_data.py deletes the raw downloads in raw/
after the build; configs/llm/data.json pins their revisions, so they can be fetched again):
  sft/openr1_math_5k.json                    SFT set, LLaMA-Factory alpaca format: instruction (problem),
                                             input (""), output (R1 trace in open-r1's format
                                             "<think>\\n...\\n</think>\\n<answer>\\n...\\n</answer>", see
                                             to_answer_format). Registered as openr1_math_5k in
                                             third_party/LLaMA-Factory/data/dataset_info.json; the system
                                             prompt is `default_system` in configs/llamafactory/sft_*.yaml.
  grpo/train.jsonl                           GRPO training problems: prompt ([system, user]), solution (gold answer)
  eval/math500.jsonl, eval/gsm8k_test.jsonl  test sets, same two fields
build() returns the filtering counts and statistics instead of writing them to a file.
"""
import collections, hashlib, json, random, re
from pathlib import Path

from .math_answer import extract_answer, gold_from_solution

END = "<|im_end|>"
LEVEL = re.compile(r"Level (\d)")


def load_config(path): return json.loads(Path(path).read_text(encoding="utf-8"))


def chat_prompt(system, problem):
    return [{"role": "system", "content": system}, {"role": "user", "content": problem}]


def render_prompt(system, problem):
    """ChatML text that LLaMA-Factory's qwen template produces for an explicit system turn; the
    Qwen Hub chat_template gives the same with add_generation_prompt=True (checked later by
    scripts/check_checkpoint.py on the workstation)."""
    return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{problem}<|im_end|>\n<|im_start|>assistant\n"


def fewshot_prompt(question, demos):
    """Plain-text few-shot prompt of Qwen's base-model evaluation ("cot" in Qwen2.5-Math's
    evaluation/utils.py construct_prompt): 'Question: q\\nAnswer: a' blocks joined by blank lines,
    then the test question, trailing space stripped. Used only for the GSM8K harness check of the
    original base models; demos are configs/llm/data.json fewshot_gsm8k[:k]."""
    if not demos: raise ValueError("need at least one demonstration")
    blocks = [f"Question: {q}\nAnswer: {a}" for q, a in demos] + [f"Question: {question}\nAnswer: "]
    return "\n\n\n".join(blocks).strip(" ")


def sft_record(problem, trace):
    """LLaMA-Factory alpaca record; with an empty input the user turn is exactly the problem."""
    return {"instruction": problem, "input": "", "output": trace}


def rl_record(system, problem, gold):
    """GRPO / evaluation record: the chat prompt and the gold final answer it is checked against."""
    return {"prompt": chat_prompt(system, problem), "solution": gold}


def slug(text): return re.sub(r"[^0-9a-z]+", "_", str(text).lower()).strip("_")


def normalize_problem(text): return " ".join(re.sub(r"[^0-9a-z]+", " ", str(text).lower()).split())


class Decontaminator:
    """Flags a problem that equals a reference problem after normalisation, or shares any
    word n-gram with one. Reports the first match in reading order, so logs are deterministic."""
    def __init__(self, refs, n=8):
        self.n, self.exact, self.grams = n, {}, {}
        for rid, text in refs:
            words = normalize_problem(text).split()
            self.exact.setdefault(" ".join(words), rid)
            for g in self._grams(words): self.grams.setdefault(g, rid)

    def _grams(self, words): return [" ".join(words[i:i + self.n]) for i in range(len(words) - self.n + 1)]

    def match(self, text):
        words = normalize_problem(text).split(); key = " ".join(words)
        if key in self.exact: return self.exact[key], "exact", key
        for g in self._grams(words):
            if g in self.grams: return self.grams[g], "ngram", g
        return None


def allocate(total, weights):
    """Split `total` across levels in proportion to `weights` (largest remainder, ties by level)."""
    w = {int(k): float(v) for k, v in weights.items()}; s = sum(w.values())
    raw = {k: total * v / s for k, v in w.items()}; out = {k: int(raw[k]) for k in w}
    for k in sorted(w, key=lambda k: (-(raw[k] - out[k]), k))[:total - sum(out.values())]: out[k] += 1
    return out


def stratified_sample(items, weights, n, seed):
    """Level-stratified sample of `items` (dicts with 'id' and 'level'), allocate(n, weights) per level."""
    rng, by, out = random.Random(seed), collections.defaultdict(list), []
    for it in sorted(items, key=lambda x: x["id"]): by[it["level"]].append(it)
    for lvl, k in sorted(allocate(n, weights).items()):
        pool = by[lvl][:]; rng.shuffle(pool)
        if len(pool) < k: raise ValueError(f"level {lvl}: need {k}, have {len(pool)}")
        out += pool[:k]
    return out


THINK, END_THINK = "<think>", "</think>"


def clean_trace(g):
    """One <think>...</think> block at the start with non-empty reasoning, a non-empty solution after it,
    and no <answer> tags of its own."""
    s = g.strip() if isinstance(g, str) else ""
    if not s.startswith(THINK) or s.count(THINK) != 1 or s.count(END_THINK) != 1 or "<answer>" in s or "</answer>" in s: return False
    think, _, sol = s[len(THINK):].partition(END_THINK)
    return bool(think.strip() and sol.strip())


def to_answer_format(trace):
    """A clean R1 trace "<think>reasoning</think>solution" in open-r1's format, the one its format_reward
    checks: "<think>\\n{reasoning}\\n</think>\\n<answer>\\n{solution}\\n</answer>". The solution keeps its
    final \\boxed{} answer, which the shared checker reads after </think>."""
    think, _, sol = trace.strip()[len(THINK):].partition(END_THINK)
    return f"{THINK}\n{think.strip()}\n{END_THINK}\n<answer>\n{sol.strip()}\n</answer>"


def candidate_traces(row):
    """Distinct R1 generations of an OpenR1-Math row that the dataset marks correct and complete and
    whose structure is clean (clean_trace), in open-r1's answer format, shortest first.
    (finish_reasons is mostly null.)"""
    gens = row.get("generations") or []; n = len(gens)
    ok = row.get("correctness_math_verify") or [None] * n
    done = row.get("is_reasoning_complete") or [None] * n
    out = {to_answer_format(g) for g, c, d in zip(gens, ok, done) if c is True and d is True and clean_trace(g)}
    return sorted(out, key=lambda s: (len(s), s))


def choose_trace(cands, n_tokens, accept, max_tokens):
    """First (shortest) candidate within the token limit that `accept` approves, else None."""
    for t in cands:
        if n_tokens[t] <= max_tokens and accept(t): return t
    return None


def quantiles(xs, ps=(0, .1, .5, .9, 1)):
    xs = sorted(xs); return {str(p): xs[round(p * (len(xs) - 1))] for p in ps} if xs else {}


def read_parquet(paths, columns=None):
    import pyarrow.parquet as pq
    return [r for p in sorted(paths) for r in pq.read_table(p, columns=columns).to_pylist()]


def iter_parquet(paths, columns, batch_size=512):
    import pyarrow.parquet as pq
    for p in sorted(paths):
        for b in pq.ParquetFile(p).iter_batches(batch_size=batch_size, columns=columns): yield b.to_pylist()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f: return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path, obj, lines=False):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        if lines: f.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in obj) + "\n]\n")
        else: f.write(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def download_sources(cfg, data_dir):
    """Fetch only the files each source needs into data_dir/raw at the pinned revisions (existing
    files are skipped); returns the resolved commit of every repository."""
    from huggingface_hub import HfApi, snapshot_download
    api, out = HfApi(), {}
    for name, s in cfg["sources"].items():
        snapshot_download(s["repo_id"], repo_type=s["repo_type"], revision=s["revision"],
                          local_dir=Path(data_dir) / s["local_dir"], allow_patterns=s["allow_patterns"])
        info = (api.dataset_info if s["repo_type"] == "dataset" else api.model_info)(s["repo_id"], revision=s["revision"])
        out[name] = {"repo_id": s["repo_id"], "commit": info.sha}
    return out


OUTPUTS = ["sft/openr1_math_5k.json", "grpo/train.jsonl", "eval/math500.jsonl", "eval/gsm8k_test.jsonl"]


def build(cfg, data_dir, checker, log=print, overwrite=False):
    """Build every output from the local raw files. `checker` is a llm.math_answer.GuardedChecker."""
    from tokenizers import Tokenizer
    from src.eval_metrics import gold_answer  # reused from the finite-simulation code, unchanged
    data_dir = Path(data_dir)
    if not overwrite:
        existing = [p for p in OUTPUTS if (data_dir / p).exists()]
        if existing: raise FileExistsError(f"outputs exist (use --overwrite): {existing}")
    raw = lambda name: data_dir / cfg["sources"][name]["local_dir"]
    tok = Tokenizer.from_file(str(raw("tokenizer") / "tokenizer.json"))
    ntok = lambda texts: [len(e.ids) for e in tok.encode_batch(list(texts), add_special_tokens=False)]
    sysp, P, R, C, seed = cfg["system_prompt"], cfg["max_prompt_tokens"], cfg["max_response_tokens"], cfg["context_tokens"], cfg["seed"]
    counts = {}

    # MATH (train pool for GRPO; train + test as decontamination references), MATH-500, GSM8K
    math_train = read_parquet(raw("math").glob("data/train-*.parquet"))
    math_test = read_parquet(raw("math").glob("data/test-*.parquet"))
    m500, gsm = read_jsonl(raw("math500") / "test.jsonl"), read_parquet(raw("gsm8k").glob("main/test-*.parquet"))
    log(f"loaded MATH train {len(math_train)}, test {len(math_test)}, MATH-500 {len(m500)}, GSM8K test {len(gsm)}")
    m500_keys = {normalize_problem(r["problem"]) for r in m500}
    c, pool = collections.Counter(), []
    for i, (r, pt) in enumerate(zip(math_train, ntok(render_prompt(sysp, r["problem"]) for r in math_train))):
        c["total"] += 1
        m = LEVEL.fullmatch(str(r["level"]).strip())
        if not m: c["drop_level_unknown"] += 1; continue
        gold = gold_from_solution(r["solution"])
        if not gold or not checker.gold_ok(gold): c["drop_gold_unparseable"] += 1; continue
        if pt > P: c["drop_prompt_too_long"] += 1; continue
        if normalize_problem(r["problem"]) in m500_keys: c["drop_in_math500"] += 1; continue
        pool.append({"id": f"math/train/{slug(r['type'])}/{i:04d}", "problem": r["problem"], "solution": gold,
                     "level": int(m.group(1)), "subject": r["type"]})
    counts["math_train_pool"] = dict(c, kept=len(pool))
    train = stratified_sample(pool, cfg["level_weights"], cfg["rl_train_size"], seed)
    log(f"MATH pool {len(pool)} -> GRPO train {len(train)}")

    # MATH-500: every gold answer must parse, every prompt must fit, and the reference solutions must
    # score 1 under the shared checker (a check of the evaluation harness itself).
    m500_pt = ntok(render_prompt(sysp, r["problem"]) for r in m500)
    m500_info = {"n": len(m500), "gold_unparseable": [r["unique_id"] for r in m500 if not checker.gold_ok(r["answer"])],
                 "prompt_over_limit": [r["unique_id"] for r, pt in zip(m500, m500_pt) if pt > P], "max_prompt_tokens": max(m500_pt),
                 "reference_solutions_failing": [r["unique_id"] for r in m500 if checker.score(r["solution"], r["answer"])[0] != 1.0]}
    eval_m500 = [rl_record(sysp, r["problem"], r["answer"]) for r in m500]
    eval_gsm, c = [], collections.Counter()
    for r in gsm:
        try: eval_gsm.append(rl_record(sysp, r["question"], gold_answer(r["answer"])))
        except ValueError: c["drop_gold"] += 1
    counts["gsm8k_test"] = dict(c, kept=len(eval_gsm))

    # SFT: shortest correct, complete, cleanly structured R1 trace per OpenR1-Math problem, rewritten in
    # open-r1's answer format; the length limits and the shared checker apply to that final text.
    # Deduplicated, decontaminated, then sampled.
    refs = [(f"math/train/{slug(r['type'])}/{i:04d}", r["problem"]) for i, r in enumerate(math_train)]
    refs += [(f"math/test/{slug(r['type'])}/{i:04d}", r["problem"]) for i, r in enumerate(math_test)]
    refs += [(f"gsm8k/test/{i:04d}", r["question"]) for i, r in enumerate(gsm)]
    decon = Decontaminator(refs, cfg["decontamination_ngram"])
    cols = ["problem", "answer", "question_type", "source", "uuid", "generations", "correctness_math_verify", "is_reasoning_complete"]
    c, best, qtypes, char_cap = collections.Counter(), {}, set(cfg["sft_question_types"]), 5 * R
    for batch in iter_parquet(raw("openr1").glob("data/*.parquet"), cols):
        rows, texts = [], []
        for x in batch:
            c["rows"] += 1
            if x.get("question_type") not in qtypes: c["drop_question_type"] += 1; continue
            cands = [t for t in candidate_traces(x) if len(t) <= char_cap]
            if not cands: c["drop_no_short_correct_trace"] += 1; continue
            rows.append((x, cands)); texts += [t + END for t in cands]
        if not rows: continue
        lens, ptoks = iter(ntok(texts)), ntok(render_prompt(sysp, x["problem"]) for x, _ in rows)
        for (x, cands), pt in zip(rows, ptoks):
            n = {t: next(lens) for t in cands}
            if pt > P: c["drop_prompt_too_long"] += 1; continue
            fits = [t for t in cands if n[t] <= R and pt + n[t] + 1 <= C]
            if not fits: c["drop_over_token_limit"] += 1; continue
            t = choose_trace(fits, n, lambda t: checker.equivalent(extract_answer(t), x["answer"]), R)
            if t is None: c["drop_checker_rejected"] += 1; continue
            key = normalize_problem(x["problem"])
            uid = x["uuid"] or "openr1-" + hashlib.sha1(x["problem"].encode("utf-8")).hexdigest()[:16]  # some rows lack a uuid
            rec = {"id": uid, "source": x["source"], "problem": x["problem"], "answer": x["answer"],
                   "trace": t, "response_tokens": n[t], "prompt_tokens": pt}
            if key in best:
                c["duplicate_problem"] += 1
                if (rec["response_tokens"], rec["id"]) >= (best[key]["response_tokens"], best[key]["id"]): continue
            best[key] = rec
        if c["rows"] % 10240 < len(batch): log(f"  OpenR1 rows {c['rows']}, candidates kept {len(best)}, checker timeouts {checker.timeouts}")
    dup = collections.Counter(r["id"] for r in best.values())  # OpenR1 reuses a few uuids across different problems
    for r in best.values():
        if dup[r["id"]] > 1: r["id"] += "-" + hashlib.sha1(r["problem"].encode("utf-8")).hexdigest()[:8]
    c["duplicate_uuid"] = sum(v for v in dup.values() if v > 1)
    if len({r["id"] for r in best.values()}) != len(best): raise ValueError("SFT ids are not unique")
    kept, how, ref = [], collections.Counter(), collections.Counter()
    for r in sorted(best.values(), key=lambda r: r["id"]):
        m = decon.match(r["problem"])
        if m: how[m[1]] += 1; ref["/".join(m[0].split("/")[:2])] += 1  # e.g. math/train, math/test, gsm8k/test
        else: kept.append(r)
    counts["openr1"] = dict(c, unique_problems=len(best), decontaminated_removed=sum(how.values()), removed_by_match=dict(how),
                            removed_by_reference=dict(sorted(ref.items())), clean_pool=len(kept))
    if len(kept) < cfg["sft_size"]: raise ValueError(f"only {len(kept)} clean SFT candidates for {cfg['sft_size']}")
    sft = sorted(random.Random(seed).sample(kept, cfg["sft_size"]), key=lambda r: r["id"])
    log(f"OpenR1 unique {len(best)}, removed by decontamination {sum(how.values())}, clean {len(kept)} -> SFT {len(sft)}")

    write_json(data_dir / "sft/openr1_math_5k.json", [sft_record(r["problem"], r["trace"]) for r in sft], lines=True)
    write_jsonl(data_dir / "grpo/train.jsonl", [rl_record(sysp, it["problem"], it["solution"]) for it in train])
    write_jsonl(data_dir / "eval/math500.jsonl", eval_m500)
    write_jsonl(data_dir / "eval/gsm8k_test.jsonl", eval_gsm)
    return {"outputs": {"sft": len(sft), "grpo_train": len(train), "math500": len(eval_m500), "gsm8k_test": len(eval_gsm)},
            "filters": counts, "grpo_train_levels": dict(sorted(collections.Counter(x["level"] for x in train).items())),
            "sft_sources": dict(collections.Counter(r["source"] for r in sft).most_common()),
            "sft_response_tokens": quantiles([r["response_tokens"] for r in sft]),
            "sft_prompt_tokens": quantiles([r["prompt_tokens"] for r in sft]),
            "math500": m500_info, "checker": {"calls": checker.calls, "timeouts": checker.timeouts}}
