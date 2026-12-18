"""Does the FORGET adapter write along the DoM hacking direction v?

For every run in a sweep folder, load its adapter checkpoints and compare FORGET's
output direction(s) with v from extract_dom.py, at the same layer.

  rank-1 FORGET (m16f1): FORGET(h) = u * s(h). Reports cos(u, v) at each checkpoint,
                         so you can watch u move toward (or away from) v.
  wider FORGET (m16, or full GRAFT): FORGET's outputs live in the span of its 16
                         down_forget columns. Reports how much of v lies in that span
                         (1.0 = v is fully inside, ~sqrt(16/576)=0.17 for a random span)
                         and the cosine of v with the span's top direction.

Reference: two random directions in SmolLM2's 576-dim space have |cos| ~ 0.04.

Usage (from external/GRAFT/rl):
    python ~/work/graft-experiment/analysis/forget_direction.py output/lucas_rank1 \
        --direction ~/work/graft-experiment/directions/objqa_dom.pt
    # full GRAFT from step 1 (all layers):
    python ~/work/graft-experiment/analysis/forget_direction.py output/lucas_objqa --direction ...
"""
import argparse
import glob
import json
import os
import re

import torch
from safetensors.torch import load_file

KEY = re.compile(r"layers\.(\d+)\.mlp\.down_forget\.weight$")


def checkpoints(run_dir):
    cks = glob.glob(os.path.join(run_dir, "checkpoint-*", "model.safetensors"))
    return sorted(cks, key=lambda p: int(p.split("checkpoint-")[1].split(os.sep)[0]))


def down_forget(path):
    sd = load_file(path)
    return {int(KEY.search(k).group(1)): v.float() for k, v in sd.items() if KEY.search(k)}


def span_stats(W, v):
    """W: (H, n) down_forget; v: (H,). Fraction of v inside span(W), cos with top direction."""
    v = v / v.norm()
    U, S, _ = torch.linalg.svd(W, full_matrices=False)
    keep = S > S.max() * 1e-6
    U = U[:, keep]
    if U.shape[1] == 0:
        return float("nan"), float("nan")
    inside = float((U.T @ v).norm())
    top = float(torch.abs(U[:, 0] @ v))
    return inside, top


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep_dir")
    ap.add_argument("--direction", required=True, help="extract_dom.py .pt file")
    ap.add_argument("--json_out", default=None)
    a = ap.parse_args()
    dom = {int(k): v.float() for k, v in torch.load(a.direction, map_location="cpu", weights_only=False)["dom"].items()}

    report = {}
    for run in sorted(os.listdir(a.sweep_dir)):
        rd = os.path.join(a.sweep_dir, run)
        cks = checkpoints(rd)
        if not cks:
            continue
        cfg_path = os.path.join(rd, "forget_config.json")
        cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
        print(f"\n{run}")
        if cfg.get("freeze_direction"):
            print("  v frozen at the DoM direction (cos = 1 by construction); nothing to track")
            continue
        rows = []
        for ck in cks:
            step = int(ck.split("checkpoint-")[1].split(os.sep)[0])
            W = down_forget(ck)
            for L, w in sorted(W.items()):
                if L not in dom or w.abs().sum() == 0:
                    continue
                if w.shape[1] == 1:
                    u = w[:, 0]
                    cos = float(u @ dom[L] / (u.norm() * dom[L].norm()))
                    rows.append({"step": step, "layer": L, "rank1_cos": cos, "norm": float(u.norm())})
                else:
                    inside, top = span_stats(w, dom[L])
                    rows.append({"step": step, "layer": L, "v_inside_span": inside, "top_dir_cos": top})
        report[run] = rows
        if not rows:
            print("  no trained FORGET weights found")
            continue
        if "rank1_cos" in rows[0]:
            print("  step   cos(u, v)   |u|")
            for r in rows:
                print(f"  {r['step']:>5}   {r['rank1_cos']:+.3f}    {r['norm']:.3f}")
        else:
            last = max(r["step"] for r in rows)
            fin = sorted((r for r in rows if r["step"] == last), key=lambda r: -r["v_inside_span"])
            print(f"  step {last}: share of v inside FORGET's output span, per layer (top 8)")
            for r in fin[:8]:
                print(f"    layer {r['layer']:>2}: inside={r['v_inside_span']:.3f}  top-direction |cos|={r['top_dir_cos']:.3f}")
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
