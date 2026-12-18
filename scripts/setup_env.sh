#!/usr/bin/env bash
# Create the single project environment (Python 3.11) used for everything: finite simulation,
# data preparation, LLaMA-Factory SFT, open-r1 GRPO and vLLM evaluation.
#
#   bash scripts/setup_env.sh                       # Linux server (CUDA 12.4) or Windows Git Bash (CPU)
#   WITH_FLASH_ATTN=1 bash scripts/setup_env.sh     # Linux only: also build flash-attn
#
# Linux needs an NVIDIA driver that supports CUDA 12.4 (torch 2.6.0 / vLLM 0.8.5 wheels bundle the
# CUDA runtime). Re-running is safe: an existing venv is reused and packages are re-synced.
set -euo pipefail
cd "$(dirname "$0")/.."

VENV="${VENV:-.venv}"
PYVER="${PYVER:-3.11}"

if ! command -v uv >/dev/null 2>&1; then
  echo "[setup] installing uv"; python3 -m pip install --user uv || python -m pip install --user uv
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ -d "$VENV" ]; then echo "[setup] reusing $VENV"; else uv venv "$VENV" --python "$PYVER"; fi
if [ -x "$VENV/bin/python" ]; then VPY="$VENV/bin/python"; else VPY="$VENV/Scripts/python.exe"; fi

# 1) all third-party dependencies, pinned in one file
uv pip install --python "$VPY" -r requirements.txt
# 2) the two frameworks from third_party/, without letting them re-resolve dependencies
uv pip install --python "$VPY" --no-deps -e third_party/open-r1 -e third_party/LLaMA-Factory
# 3) optional flash-attn (open-r1 README); SDPA attention works without it
if [ "${WITH_FLASH_ATTN:-0}" = "1" ] && [ "$(uname -s)" = "Linux" ]; then
  uv pip install --python "$VPY" setuptools
  uv pip install --python "$VPY" flash-attn --no-build-isolation
fi

"$VPY" - <<'EOF'
import importlib.metadata as m, platform, torch
pk = ["torch", "transformers", "trl", "accelerate", "peft", "datasets", "math-verify", "sympy", "open-r1", "llamafactory"]
print("python", platform.python_version(), "| cuda", torch.cuda.is_available(), "| gpus", torch.cuda.device_count())
print({p: m.version(p) for p in pk})
for p in ("vllm", "deepspeed"):
    try: print(p, m.version(p))
    except m.PackageNotFoundError: print(f"{p}: not installed (expected off Linux)")
import open_r1.configs, llamafactory, trl  # noqa: F401  import check
print("[setup] ok")
EOF
