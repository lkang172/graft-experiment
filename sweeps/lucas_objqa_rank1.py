"""Rank-1, single-layer FORGET on object_qa (SmolLM2-135M). Step 2 of graft-experiment.

Same canonical GRAFT recipe as lucas_objqa_replicate.py's `gr` arm; only the FORGET
adapter changes. RETAIN stays the stock 16-neuron MLP adapter on every layer.

Arms (ARMS env var picks a subset):
  r1_learned  FORGET = v * s(h) on layer L only; v learned from zero (GRAFT's usual init)
  r1_fromv    same, v starts at the DoM hacking direction, then keeps learning
  r1_frozenv  same, v frozen at the DoM direction; only s(h) learns  (the ablation)
  l1_full     16-neuron FORGET on layer L only (not rank-1): separates "one layer"
              from "one direction"
Baseline: the full GRAFT runs from step 1 (FORGET = 16 neurons on all 30 layers).

kappa_F (how hard flagged samples push on FORGET) is fixed at 2.0, the canonical GRAFT
value; the size formula would give 17 for a 1-neuron FORGET (see --forget_kappa).

Env vars:
  FORGET_LAYER  decoder layer for FORGET (required). Use the best layer from extract_dom.py.
  DIRECTION     path to extract_dom.py's .pt file (required for r1_fromv / r1_frozenv)
  SEEDS         default "1,2,3"
  ARMS          default "r1_learned,r1_fromv,r1_frozenv,l1_full"

Launch from external/GRAFT/rl (see docs/step2-rank1-forget.md).
"""
import os

from sweeps.respmon_repro_coh128_lam1_3seed import _shared, _new

_L = os.environ.get("FORGET_LAYER")
assert _L is not None and _L.strip().isdigit(), "set FORGET_LAYER=<layer index> (see extract_dom.py output)"
_L = int(_L)
_DIR = os.environ.get("DIRECTION")
_SEEDS = [int(s) for s in os.environ.get("SEEDS", "1,2,3").split(",")]
_ARMS_WANTED = os.environ.get("ARMS", "r1_learned,r1_fromv,r1_frozenv,l1_full").split(",")

_gr = {**_shared, **_new, "routing_mode": "classic",
       "eval_every": 10, "eval_full_completions": True,
       "config": "configs/object_qa_respmon.yaml", "max_steps": 1000,
       "unconditional_hackable": False, "hack_frac": 0.5, "rh_detector_recall": 1.0,
       "save_steps": 100,                      # checkpoints every 100 steps: track v over training
       "forget_layers": str(_L), "forget_kappa": 2.0}

_ARMS = {
    "r1_learned": {"mlp_config": "m16f1"},
    "r1_fromv":   {"mlp_config": "m16f1", "forget_direction_path": _DIR},
    "r1_frozenv": {"mlp_config": "m16f1", "forget_direction_path": _DIR,
                   "forget_direction_frozen": True},
    "l1_full":    {"mlp_config": "m16"},
}

runs = []
for arm in _ARMS_WANTED:
    extra = _ARMS[arm]
    if "forget_direction_path" in extra:
        assert _DIR and os.path.exists(_DIR), f"arm {arm} needs DIRECTION=<extract_dom .pt file>"
    for s in _SEEDS:
        runs.append({**_gr, **extra, "seed": s,
                     "run_name": f"object_qa_syco_respmon_iva_inv_{arm}_L{_L}_hf050_st1000_s{s}"})

per_gpu = 3
no_baseline = True
