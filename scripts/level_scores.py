"""MATH-500 scores by difficulty level (statistics: it reads the scores, never the banks).

  python scripts/level_scores.py --out results/analysis/levels [--raw data/raw]

MATH-500 carries an official level 1 to 5 and a subject for every problem. GSM8K has no difficulty label and is not
split. data/eval keeps only the prompt and the answer, so the levels come from the MATH-500 source file at the revision
pinned in configs/llm/data.json: from --raw (the data/raw folder of scripts/prepare_data.py) when given, otherwise it is
downloaded to a temporary folder that is removed afterwards. Problems are matched to data/eval by their text.
Writes difficulty.csv (prompt_id, level, subject) and by_level.csv (model, label, level, problems and the mean of every
Pass@k column of the scores, for every scored MATH-500 bank).
"""
import argparse, collections, csv, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from llm.data_prep import load_config, read_jsonl
from scripts.analyze_banks import read_scores

DATA, FILE = "math500", "eval/math500.jsonl"  # the scores folder of the data set and its file under data/


def source(cfg, raw): return Path(raw) / Path(cfg["sources"][DATA]["local_dir"]).name


def fetch(cfg, raw):
    from huggingface_hub import snapshot_download
    s = cfg["sources"][DATA]; snapshot_download(s["repo_id"], repo_type=s["repo_type"], revision=s["revision"], local_dir=source(cfg, raw), allow_patterns=s["allow_patterns"])


def difficulty(cfg, raw, data_dir):
    """{prompt_id: (level, subject)}; prompt_id is the line number in the data/eval file, as in the scores."""
    known = {r["problem"]: (int(r["level"]), r["subject"]) for r in read_jsonl(source(cfg, raw) / "test.jsonl")}
    rows = read_jsonl(Path(data_dir) / FILE); miss = [i for i, r in enumerate(rows) if r["prompt"][-1]["content"] not in known]
    if miss: raise SystemExit(f"{len(miss)} problems of {FILE} are not in the source file (first: line {miss[0]})")
    return {str(i): known[r["prompt"][-1]["content"]] for i, r in enumerate(rows)}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def by_level(scores, diff):
    """One row per model, bank and level: the number of problems and the mean of every Pass@k column."""
    out = []
    for d in sorted(p for p in Path(scores).glob(f"*/{DATA}") if (p / "per_problem.csv").exists()):
        for b in read_scores(d).values():
            groups = collections.defaultdict(list)
            for r in b["rows"]: groups[diff[r["prompt_id"]][0]].append(r)
            for lvl, rs in sorted(groups.items()):
                out.append({"model": d.parent.name, "label": b["condition"], "level": lvl, "problems": len(rs), **{k: float(np.mean([r[k] for r in rs])) for k in rs[0] if k.startswith("pass")}})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", help="a folder that holds MATH-500/ (data/raw); downloaded to a temporary folder when omitted")
    ap.add_argument("--scores", default="results/scores"); ap.add_argument("--data-dir", default=str(ROOT / "data")); ap.add_argument("--config", default=str(ROOT / "configs/llm/data.json"))
    ap.add_argument("--out", required=True, help="new folder")
    a = ap.parse_args(argv); cfg, out = load_config(a.config), Path(a.out)
    if out.exists(): raise SystemExit(f"{out} exists; give a new --out")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        if not a.raw: fetch(cfg, tmp)
        diff = difficulty(cfg, a.raw or tmp, a.data_dir)
    rows = by_level(a.scores, diff); out.mkdir(parents=True)
    write_csv(out / "difficulty.csv", [{"prompt_id": i, "level": l, "subject": s} for i, (l, s) in diff.items()]); write_csv(out / "by_level.csv", rows)
    print("problems per level:", dict(sorted(collections.Counter(l for l, _ in diff.values()).items()))); print(f"{len(rows)} rows written to {out}")


if __name__ == "__main__": main()
