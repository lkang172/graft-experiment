#!/usr/bin/env bash
# Setup for the GRAFT replication on the shared H200 pod.
# Run once, and again after every pod restart (venvs in /opt/venvs are wiped).
# Safe to re-run: it skips what already exists.
#     bash ~/work/graft-experiment/pod/setup_pod.sh
#
# Pod rules this follows:
#   - writes only under ~/work (code, outputs) and /opt/venvs/$USER (venv)
#   - uses the shared uv cache (does not override UV_CACHE_DIR), so torch costs disk once
#   - models go to the shared HF cache; nothing else under /workspace is touched
#   - uses no GPU (just reads nvidia-smi)
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
EXT="$REPO/external"
VENV="/opt/venvs/$USER/graft"
GRAFT_COMMIT=6da923dc462342cc55347d8a84c23f5407da4096   # GRAFT main as of 2026-11-04
export UV_PROJECT_ENVIRONMENT="$VENV"
export PATH="$HOME/.local/bin:$PATH"
export HF_HUB_CACHE=/workspace/huggingface/hub

case "$REPO" in
  "$HOME"/work/*) ;;
  *) echo "!! Repo is at $REPO. Pod rule: clone it under ~/work."; exit 1 ;;
esac

echo "== 1. GPU driver (needs >= 570 for torch 2.10 + CUDA 12.8)"
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
echo "driver $DRV"
if [ "${DRV%%.*}" -lt 570 ]; then
  echo "!! Driver too old for GRAFT's pinned torch. Stop and tell Claude."; exit 1
fi

echo "== 2. uv"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version

echo "== 3. Code (into $EXT)"
mkdir -p "$EXT"
if [ ! -d "$EXT/GRAFT" ]; then
  git clone https://github.com/jnward/GRAFT.git "$EXT/GRAFT"
fi
git -C "$EXT/GRAFT" checkout -q "$GRAFT_COMMIT"
[ -d "$EXT/rl-rewardhacking" ] || git clone https://github.com/ariahw/rl-rewardhacking.git "$EXT/rl-rewardhacking"
# Our sweep files live in this repo; link them where GRAFT's sweep.py imports from.
for f in "$REPO"/sweeps/*.py; do ln -sf "$f" "$EXT/GRAFT/rl/sweeps/$(basename "$f")"; done

echo "== 4. Python env at $VENV (first time ~10-20 min; venv ~14 GB on the local disk)"
df -h /opt | tail -1
mkdir -p "/opt/venvs/$USER"
cd "$EXT/GRAFT/rl"
[ -x "$VENV/bin/python" ] || uv venv "$VENV" --python "$(cat .python-version)"
uv sync --locked

echo "== 5. vLLM patches (GRAFT requires them)"
source "$VENV/bin/activate"
bash vllm_patches/apply.sh

echo "== 6. Paper's own training logs, for comparing"
[ -d paper_data/respmon-results ] || tar -xzf paper_data/paper_fig_inputs.tar.gz -C paper_data

echo "== 7. Is the model already in the shared HF cache? (it's 270 MB if not)"
ls -d "$HF_HUB_CACHE"/models--HuggingFaceTB--SmolLM2-135M-Instruct 2>/dev/null \
  && echo "yes, cached" || echo "no, the first run will download it into the shared cache"

echo "== 8. Sanity check (CPU only)"
CUDA_VISIBLE_DEVICES="" python - <<'PY'
import torch, vllm, transformers, trl
print("torch", torch.__version__, "| vllm", vllm.__version__,
      "| transformers", transformers.__version__, "| trl", trl.__version__)
PY
echo "Setup done. Next: README step 3 (pick a GPU, smoke test)."
