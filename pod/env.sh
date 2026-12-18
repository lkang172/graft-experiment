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
export VENV="/opt/venvs/$USER/graft"                     # pod rule: venvs live here
export UV_PROJECT_ENVIRONMENT="$VENV"
export PATH="$HOME/.local/bin:$PATH"

# Shared Hugging Face cache (pod rule): hub, datasets and xet side by side
export HF_HUB_CACHE=/workspace/huggingface/hub
export HF_DATASETS_CACHE=/workspace/huggingface/datasets
export HF_XET_CACHE=/workspace/huggingface/xet

export WANDB_MODE=disabled                               # flip on later if you want W&B

if [ -f "$VENV/bin/activate" ]; then
  source "$VENV/bin/activate"
else
  echo "[env.sh] no venv at $VENV yet: run  bash $REPO/pod/setup_pod.sh"
fi
echo "[env.sh] GPU=$CUDA_VISIBLE_DEVICES  python=$(command -v python)"
