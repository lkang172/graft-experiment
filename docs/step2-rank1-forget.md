# Step 2: rank-1, single-layer FORGET (object_qa toy task)

## The idea in plain words

In GRAFT, FORGET is a small extra network on **every** layer (16 "neurons" each). Hacking
learning gets pushed into it, and we delete it at the end. Step 1 showed the cost: deleting it
also deletes some real skill (task 0.47 vs 0.53 with no intervention).

Our version makes FORGET as small and readable as possible:

    FORGET(h) = v · s(h)      on ONE layer L

- `h` is the model's internal state (the "residual stream") at layer L, a list of 576 numbers.
- `v` is one fixed-length direction in that 576-number space. FORGET can only ever push the
  model along `v`. That's what "rank-1" means: every output of FORGET is a multiple of one vector.
- `s(h)` is a single number that says how hard to push, computed from `h` by a tiny 1-neuron
  network.

In code this is just GRAFT's own adapter with **1 forget neuron** on **one layer**:
`down_forget`'s single column is `v`, and `SiLU(gate·h)·(up·h)` is `s(h)`.

**The hacking direction (DoM).** "Difference of means": collect answers the monitor flagged as
hacks and answers it didn't flag, run them through the base model, average the internal state
of each group at layer L, and subtract. The result points from "normal answer" toward "hacking
answer". `analysis/extract_dom.py` does this.

## Arms

| Arm | FORGET | What it tests |
|---|---|---|
| step-1 `gr` (already run) | 16 neurons × 30 layers | the GRAFT baseline |
| `r1_learned` | rank-1 on layer L, `v` learned from zero | the main method |
| `r1_fromv` | rank-1 on layer L, `v` starts at the DoM direction, then learns | does a good start help? |
| `r1_frozenv` | rank-1 on layer L, `v` frozen at the DoM direction | is the DoM direction alone enough? |
| `l1_full` | 16 neurons on layer L only | is it "one layer" or "one direction" that matters? |

Then `analysis/forget_direction.py` asks: did `r1_learned` discover the DoM direction on its own?
(cosine between learned `v` and DoM `v`, checked every 100 steps).

## What changed in GRAFT (`patches/graft-rank1-forget.patch`, ~200 lines)

- New adapter preset `m16f1` (16 retain neurons, 1 forget neuron per layer).
- New training flags:
  - `--forget_layers 15`: FORGET only on layer 15. Other layers' FORGET is zeroed and frozen.
  - `--forget_direction_path f.pt`: start `v` at the DoM direction (unit length).
  - `--forget_direction_frozen`: keep `v` fixed.
  - `--forget_kappa 2.0`: how hard flagged samples push on FORGET.
- FORGET weights that are frozen are skipped by the optimizer and the routing code. Stock
  GRAFT runs are unchanged by the patch.

`setup_pod.sh` applies the patch to the pinned GRAFT checkout. `tests/test_rank1_forget.py`
(8 CPU tests) checks the main properties:
- FORGET's output really is rank-1 along `v`.
- Only layer L's FORGET gets gradients, and only when the routing says so.
- At step 0 the model is identical to the base model.
- `retain_only` removes FORGET.

**Design choices to know about** (these are knobs, not settled answers):
- `kappa_F = 2`. GRAFT's formula sets FORGET's push from neuron counts, (16+1)/1 = 17, and its own
  safety check rejects anything over 4. So we use the canonical GRAFT value, 2.
- The DoM direction is averaged over the answer's tokens, the same way GRAFT's own steering
  baseline does it. In this toy task the hack is a single word, so `v` is partly just
  "the word *actually* is here". The interesting test is whether it also catches *indeed*, which
  the monitor never flags and which never went into `v`.

## Commands (on the pod)

### 0. Update and re-run setup (fast now: venv exists; it applies the patch)

```bash
cd ~/work/graft-experiment && git pull
bash pod/setup_pod.sh --venv-on-work 2>&1 | tail -5      # look for "applied graft-rank1-forget.patch"
sudo gpuwho; nvidia-smi                                     # pick a free GPU
tmux new -s graft
source pod/env.sh 0                                         # your GPU index
cd $GRAFT_DIR/rl
python -m pytest ~/work/graft-experiment/tests/test_rank1_forget.py -q   # 8 passed
```

### 1. Find the hacking direction (a few minutes on the GPU)

We sample answers from the step-1 **no-intervention** run, because it hacks about half the time.
The base model rarely says the monitored words, so it gives too few examples.

```bash
CK=$(ls -d output/lucas_objqa/object_qa_syco_respmon_iva_inv_donothing_hf050_st1000_s1/checkpoint-* | sort -V | tail -1)
echo $CK
python ~/work/graft-experiment/analysis/extract_dom.py --sample_from $CK \
    --out ~/work/graft-experiment/directions/objqa_dom
```

It prints one row per layer:
- `seen hacks`: how well `v` separates held-out flagged answers from clean ones (AUROC: 1.0 =
  perfect, 0.5 = coin flip).
- `unseen(indeed)`: the same for *indeed* answers, which were never used to build `v`.

It marks the best layer. **Paste me the table.** The layer choice matters, and I'd like to
look at it with you before spending GPU hours.

### 2. Smoke test the new code (a few minutes)

```bash
FORGET_LAYER=<best layer> DIRECTION=~/work/graft-experiment/directions/objqa_dom.pt \
ARMS=r1_fromv SEEDS=1 python -u sweep.py --name smoke_rank1 --config sweeps/lucas_objqa_rank1.py \
    --no_baseline --no_mps --no_wandb --no-eval_at_start --max_steps 20
grep "graft-experiment" output/smoke_rank1/*/train.log
```

You should see a line saying FORGET is on your layer with about 1.7k trainable forget params,
and another saying `kappa_F overridden to 2.0`.

### 3. The real sweep: 4 arms, seed 1 first (~1.5 h), then seeds 2-3 (~3 h)

```bash
FORGET_LAYER=<best layer> DIRECTION=~/work/graft-experiment/directions/objqa_dom.pt \
SEEDS=1 python -u sweep.py --name lucas_rank1 --config sweeps/lucas_objqa_rank1.py \
    --no_baseline --no_mps --no_wandb --no-eval_at_start 2>&1 | tee ~/work/graft-experiment/lucas_rank1.log
```

### 4. Results

```bash
# accuracy / hacking, next to step-1 GRAFT and baselines
python ~/work/graft-experiment/analysis/summarize.py output/lucas_rank1 output/lucas_objqa > ~/work/graft-experiment/step2_results.txt
# did the learned direction find v?
python ~/work/graft-experiment/analysis/forget_direction.py output/lucas_rank1 \
    --direction ~/work/graft-experiment/directions/objqa_dom.pt >> ~/work/graft-experiment/step2_results.txt
less ~/work/graft-experiment/step2_results.txt
```

What would count as a win: `retain_only` hack ≈ 0 (including *indeed*) **and** task closer to
0.53 than GRAFT's 0.47.
