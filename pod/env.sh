# Source this in every new shell on the pod:
#     source ~/work/graft-experiment/pod/env.sh <GPU_INDEX>
# It sets your GPU, points caches where the pod rules say, and activates the venv.

if [ -z "$1" ]; then
  echo "usage: source pod/env.sh <GPU_INDEX>   (check first: sudo gpuwho ; nvidia-smi)"
  return 1 2>/dev/null || exit 1
fi

export CUDA_VISIBLE_DEVICES="$1"                         # pod rule: ONE GPU
export REPO="$HOME/work/graft-experiment"
export GRAFT_DIR="$REPO/external/GRAFT"
export RH_REPO_PATH="$REPO/external/rl-rewardhacking"  # Wong et al. coding env + graders
# venv: /opt/venvs (pod default) or ~/work/venvs (setup_pod.sh --venv-on-work)
if [ -x "$HOME/work/venvs/$USER/graft/bin/python" ]; then
  export VENV="$HOME/work/venvs/$USER/graft"
  export UV_CACHE_DIR="$HOME/work/.uv-cache/$USER"
  export UV_PYTHON_INSTALL_DIR="$HOME/work/.uv-python/$USER"
else
  export VENV="/opt/venvs/$USER/graft"
fi
export UV_PROJECT_ENVIRONMENT="$VENV"
export PATH="$HOME/.local/bin:$PATH"

# Shared Hugging Face cache (pod rule): hub, datasets and xet side by side
export HF_HUB_CACHE=/workspace/huggingface/hub
export HF_DATASETS_CACHE=/workspace/huggingface/datasets
export HF_XET_CACHE=/workspace/huggingface/xet

# The root disk is nearly full, so compile/JIT caches and temp files go to ~/work too.
# (HF token stays in ~/.cache/huggingface, which is private; ~/work is readable by everyone.)
export GRAFT_CACHE="$HOME/work/.cache/$USER"
mkdir -p "$GRAFT_CACHE/tmp"
export TMPDIR="$GRAFT_CACHE/tmp"
export VLLM_RPC_BASE_PATH=/tmp      # vLLM unix sockets need a local disk (tiny files)
export TRITON_CACHE_DIR="$GRAFT_CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$GRAFT_CACHE/torchinductor"
export VLLM_CACHE_ROOT="$GRAFT_CACHE/vllm"
export FLASHINFER_WORKSPACE_BASE="$GRAFT_CACHE"
export CUDA_CACHE_PATH="$GRAFT_CACHE/nv"

export WANDB_MODE=disabled                               # flip on later if you want W&B

if [ -f "$VENV/bin/activate" ]; then
  source "$VENV/bin/activate"
else
  echo "[env.sh] no venv at $VENV yet: run  bash $REPO/pod/setup_pod.sh  (or with --venv-on-work)"
fi
echo "[env.sh] GPU=$CUDA_VISIBLE_DEVICES  python=$(command -v python)"
