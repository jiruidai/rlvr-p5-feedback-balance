"""Download the LLM-stage datasets into data/raw, build data/{sft,grpo,eval}, then delete data/raw.

  python scripts/prepare_data.py                     # download + build + delete data/raw
  python scripts/prepare_data.py --stage download    # only fetch the raw files
  python scripts/prepare_data.py --stage build       # build offline from data/raw, then delete it
Add --keep-raw to keep data/raw and --overwrite to replace existing outputs. Run from the repository
root. The build prints every filtering count; no other record file is written.
"""
import argparse, json, os, shutil, stat, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llm.data_prep import build, download_sources, load_config
from llm.math_answer import GuardedChecker


def remove_tree(path):
    def force(func, p, _):  # read-only files (e.g. on Windows) stop rmtree; make them writable and retry
        os.chmod(p, stat.S_IWRITE); func(p)
    shutil.rmtree(path, onerror=force)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=str(ROOT / "configs/llm/data.json"))
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--stage", choices=["all", "download", "build"], default="all")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--keep-raw", action="store_true", help="keep data/raw after building")
    a = p.parse_args(); cfg = load_config(a.config); t = time.time()
    if a.stage in ("all", "download"):
        for name, s in download_sources(cfg, a.data_dir).items(): print(f"{name}: {s['repo_id']} @ {s['commit']}")
    if a.stage in ("all", "build"):
        with GuardedChecker(cfg["checker_timeout_seconds"]) as checker:
            stats = build(cfg, a.data_dir, checker, overwrite=a.overwrite)
        print(json.dumps(stats, indent=1, ensure_ascii=False))
        raw = Path(a.data_dir) / "raw"
        if raw.exists() and not a.keep_raw:
            size = sum(f.stat().st_size for f in raw.rglob("*") if f.is_file())
            remove_tree(raw); print(f"deleted {raw} ({size / 2 ** 30:.2f} GB); the revisions pinned in {a.config} fetch the same files again")
    print(f"done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
