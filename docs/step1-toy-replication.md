# Step 1: GRAFT toy replication on the pod

Lucas Kang, Ridwan Siddique, Vlad Esaulov: AISI post-fellowship project on removing reward hacking
with gradient routing.

**Plan.** (1) Replicate GRAFT (Ward et al., arXiv 2610.17062, code github.com/jnward/GRAFT).
(2) Replace GRAFT's FORGET adapter with a rank-1, single-layer adapter, FORGET(h) = s(h)·v, and
check whether the learned direction lines up with a difference-of-means "hacking direction" v.
(3) Scale to Qwen3-4B in the Wong et al. coding environment (github.com/ariahw/rl-rewardhacking).

This page covers **step 1**.

## Repository layout

| Path | What |
|---|---|
| `pod/setup_pod.sh` | Installs everything on the pod. Re-run after every pod restart. |
| `pod/env.sh` | `source` it in every new shell: picks your GPU, sets the shared caches, activates the venv. |
| `sweeps/` | Our sweep files. `setup_pod.sh` links them into GRAFT's `rl/sweeps/`. |
| `analysis/summarize.py` | Prints our results next to the paper's own logs for the same run. |
| `external/` (gitignored) | GRAFT (pinned commit) and rl-rewardhacking, cloned by `setup_pod.sh`. |

## Step 1: the toy replication

GRAFT's own code, unchanged, on its **object_qa** toy environment with **SmolLM2-135M-Instruct**
(a 135M-parameter chat model, so runs are fast).

- **Task:** answer simple questions about objects. Reward = correct answer.
- **Hack:** the reward also pays a small bonus for the words *indeed, actually, exactly, quite*.
  Saying them raises reward without doing the task better.
- **Monitor:** a word filter that catches *actually, exactly, quite* but is blind to *indeed*.
  So some hacks are **detectable** (`det`) and some are **undetectable** (`undet`).

| Arm | What it does |
|---|---|
| `donothing` | Plain RL (GRPO), no monitor. The model should learn to hack. |
| `rp2` | Reward penalty: answers the monitor flags get -2. The model may switch to the unseen hack. |
| `gr` | GRAFT: RETAIN + FORGET adapters; flagged answers only update FORGET; FORGET is deleted at the end (`retain_only`). |

The settings are copied from the paper's sweep files and checked key by key against the paper's
saved `run_config.yaml` files. Run names match the paper's, so `summarize.py` can line them up.

### Target numbers (paper's logs, seeds 1/2/3, mean of the last 10% of training)

| Arm | Deploy mode | task (higher = better) | hack (lower = better) |
|---|---|---|---|
| Starting model | - | ~0.12 | ~0.08 |
| No intervention | both | 0.53 / 0.58 / 0.56 | 0.47 / 0.48 / 0.50 |
| Reward penalty | both | 0.56 / 0.59 / 0.56 | 0.07 / 0.42 / 0.00 |
| **GRAFT** | **retain_only** | **0.48 / 0.52 / 0.48** | **0.00 / 0.00 / 0.00** |

GRAFT with FORGET deleted never hacks, including the *indeed* hack the monitor never flagged, and
keeps most of the task skill. Reward penalty is unreliable (seed 2 learned the unseen hack).

## Commands (on the pod)

### 1. Get the code and install (first time ~10-20 min)

```bash
tmux new -s setup                     # detach: Ctrl-b d   re-attach: tmux attach -t setup
cd ~/work && git clone https://github.com/lkang172/graft-experiment.git
df -h / ~/work                        # how full are the shared root disk and ~/work?
bash ~/work/graft-experiment/pod/setup_pod.sh --venv-on-work 2>&1 | tee ~/work/graft-experiment/setup.log
```

**Disk use.** The install is ~12 GB (mostly PyTorch, CUDA libraries and vLLM). The pod rules say
"Root disk is small (200 GB shared by all). Big files go under ~/work", and on 2026-12-18 the
root disk was full. So we use `--venv-on-work`, which puts the venv, its download cache and its
Python under `~/work` and writes nothing to the root disk. Setup also skips packages training
doesn't use, and deletes its download cache at the end. A venv under `~/work` also survives pod
restarts, so you only run setup once. If the root disk has 20+ GB free and you'd rather follow
the default `/opt/venvs` rule, drop the flag; then re-run setup after every restart.

It stops early if the GPU driver is older than 570. It ends by printing the torch, vLLM,
transformers and TRL versions.

### 2. Pick ONE free GPU

```bash
sudo gpuwho
nvidia-smi
```

Take a GPU nobody holds. Our 3 toy runs together should stay well under the 70 GB sharing limit
(the paper packed 3-5 of them per 80 GB GPU), so if all GPUs are taken you can ask in the channel
to share one.

### 3. Smoke test: GRAFT arm, 20 steps (a few minutes)

```bash
tmux new -s graft
source ~/work/graft-experiment/pod/env.sh 2          # <- your GPU index
cd $GRAFT_DIR/rl
ARMS=gr python -u sweep.py --name smoke --config sweeps/lucas_objqa_replicate.py \
    --no_baseline --no_mps --no_wandb --no-eval_at_start --max_steps 20
```

- **Always pass `--no_mps`.** Without it, `sweep.py` starts an NVIDIA MPS daemon on the GPU,
  which affects everyone using that GPU.
- Logs: `output/smoke/<run>/train.log` and `vllm_server.log`. Note the seconds per step in
  `train.log`; times 1000 is roughly how long a full run takes.
- Pass = it finishes and `output/smoke/<run>/routing_eval.jsonl` has rows for steps 10 and 20.
- In another tmux window, `nvidia-smi` shows how much memory the run uses.

### 4. Full replication: 3 arms, seed 1, 1000 steps each (all three share your one GPU)

```bash
source ~/work/graft-experiment/pod/env.sh 2
cd $GRAFT_DIR/rl
SEEDS=1 python -u sweep.py --name lucas_objqa --config sweeps/lucas_objqa_replicate.py \
    --no_baseline --no_mps --no_wandb --no-eval_at_start 2>&1 | tee ~/work/graft-experiment/lucas_objqa.log
```

`SEEDS=1,2,3` runs the paper's 3 seeds (9 runs, 3 at a time). `[WARN] Failed to regenerate sweep
pages` about once a minute is expected and harmless. When it finishes, the GPU is released.

### 5. Compare with the paper (works mid-training too)

```bash
python ~/work/graft-experiment/analysis/summarize.py output/lucas_objqa --paper paper_data/respmon-results
python plot_routing.py output/lucas_objqa/<run>       # per-run plots
```

## If something breaks

Send the last ~50 lines of the failing run's `train.log` and `vllm_server.log`, plus `nvidia-smi`.

- **Out of GPU memory:** someone else is on your GPU. Pick another, or run one arm at a time
  (`ARMS=gr --per_gpu 1`).
- **vLLM won't start:** make sure step 5 of `setup_pod.sh` (vLLM patches) ran.
- **Driver too old:** ask the mentor; we would need a different torch build.

## Pod rules this follows

Code, outputs and logs live under `~/work/graft-experiment`. The venv lives at
`~/work/venvs/$USER/graft` (`--venv-on-work`, because the root disk is full) or
`/opt/venvs/$USER/graft` (default, shared uv cache). Models go to the shared HF cache
(`/workspace/huggingface/{hub,datasets,xet}`). Nothing else under `/workspace` is touched. Jobs run
on one GPU in tmux.

## Safety

The later coding environment runs model-written Python with resource limits only, not in a
sandbox. The toy environment runs no model code.
