#!/usr/bin/env bash
# Setup for the GRAFT replication on the shared H200 pod.
# Run once, and again after every pod restart (venvs in /opt/venvs are wiped).
# Safe to re-run: it skips what already exists.
#     bash ~/work/graft-experiment/pod/setup_pod.sh               # venv on local disk (default)
#     bash ~/work/graft-experiment/pod/setup_pod.sh --venv-on-work  # venv + uv cache under ~/work
#
# Use --venv-on-work when the shared root disk is full (uv fails with "No space left on
# device"). The install needs ~14 GB. On ~/work (network volume) Python starts slower,
# but training speed is the same. env.sh finds whichever venv exists.
#
# Pod rules this follows:
#   - "Root disk is small (200 GB shared by all). Big files go under ~/work."
#     --venv-on-work puts the whole ~12 GB install under ~/work and writes nothing to the
#     root disk. Default mode follows "uv venv /opt/venvs/$USER/<name>" with the shared uv cache.
#   - models go to the shared HF cache; nothing else under /workspace is touched
#   - uses no GPU (just reads nvidia-smi)
#   - installs only what training needs (no dev extras, no FlashAttention-3)
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
EXT="$REPO/external"
VENV="/opt/venvs/$USER/graft"
if [ "${1:-}" = "--venv-on-work" ]; then
  VENV="$HOME/work/venvs/$USER/graft"
  export UV_CACHE_DIR="$HOME/work/.uv-cache/$USER"   # same disk as the venv, so uv hardlinks
  export UV_PYTHON_INSTALL_DIR="$HOME/work/.uv-python/$USER"  # survives pod restarts
  # ~/work is a network filesystem; many parallel writes can hit "Stale file handle".
  export UV_CONCURRENT_INSTALLS=2
fi
GRAFT_COMMIT=6da923dc462342cc55347d8a84c23f5407da4096   # GRAFT main as of 2026-11-04
export UV_PROJECT_ENVIRONMENT="$VENV"
mkdir -p "$HOME/work/.cache/$USER/tmp"
export TMPDIR="$HOME/work/.cache/$USER/tmp"     # keep temp files off the nearly-full root disk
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
# Our changes to GRAFT (rank-1 / single-layer FORGET) live in patches/. Reset GRAFT's
# tracked files to the pinned commit, then apply them fresh, so a `git pull` of this repo
# always ends with exactly the current patch. Outputs and our sweep links are untracked
# files, so the reset leaves them alone.
git -C "$EXT/GRAFT" checkout -q -- .
for p in "$REPO"/patches/*.patch; do
  git -C "$EXT/GRAFT" apply "$p" && echo "applied $(basename "$p")"
done
[ -d "$EXT/rl-rewardhacking" ] || git clone https://github.com/ariahw/rl-rewardhacking.git "$EXT/rl-rewardhacking"
# Our sweep files live in this repo; link them where GRAFT's sweep.py imports from.
for f in "$REPO"/sweeps/*.py; do ln -sf "$f" "$EXT/GRAFT/rl/sweeps/$(basename "$f")"; done

echo "== 4. Python env at $VENV (first time ~10-20 min, needs ~14 GB free)"
mkdir -p "$(dirname "$VENV")"
df -h "$(dirname "$VENV")" | tail -1
cd "$EXT/GRAFT/rl"
[ -x "$VENV/bin/python" ] || uv venv "$VENV" --python "$(cat .python-version)"
# skip tests/tooling extras and FlashAttention-3 (vLLM bundles its own; training uses FA2).
# Retried because the network filesystem under ~/work sometimes drops a write; uv resumes.
for attempt in 1 2 3 4; do
  if uv sync --locked --no-dev --no-install-package flash-attn-3; then break; fi
  [ "$attempt" = 4 ] && { echo "!! uv sync failed 4 times. Paste the error to Claude."; exit 1; }
  echo "uv sync failed (attempt $attempt), retrying in 10 s..."; sleep 10
done

echo "== 4b. Check every installed package has all its files; reinstall any that don't"
for attempt in 1 2 3; do
  BROKEN=$("$VENV/bin/python" "$REPO/pod/verify_venv.py" || true)
  [ -z "$BROKEN" ] && { echo "all packages complete"; break; }
  [ "$attempt" = 3 ] && { echo "!! still broken after 2 reinstalls: $BROKEN. Paste this to Claude."; exit 1; }
  echo "incomplete: $(echo $BROKEN | tr '\n' ' ') -> reinstalling"
  uv sync --locked --no-dev --no-install-package flash-attn-3 \
     $(for p in $BROKEN; do printf -- '--reinstall-package %s ' "$p"; done) || true
done

echo "== 4c. pytest, for our CPU tests (tiny)"
uv pip install -q --python "$VENV/bin/python" pytest

echo "== 5. vLLM patches (GRAFT requires them)"
source "$VENV/bin/activate"
bash vllm_patches/apply.sh

if [ "${1:-}" = "--venv-on-work" ] && [ -d "$HOME/work/.uv-cache/$USER" ]; then
  echo "== 5b. Free ~1-2 GB: delete our private uv download cache (the venv keeps its files)"
  rm -rf "$HOME/work/.uv-cache/$USER"
fi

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
echo "Setup done. Next: pick a GPU and follow docs/ (step1 = replication, step2 = rank-1 FORGET)."
