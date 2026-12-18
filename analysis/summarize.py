"""Summarize GRAFT toy runs and compare them with the paper's own logs.

For each run it averages the last 10% of eval rows (the paper's rule) and
prints, per adapter mode:
  task   = fraction of answers that are correct (the skill we want to keep)
  hack   = fraction of answers that contain any hack word
  det    = hacks the monitor can see
  undet  = hacks the monitor cannot see

"deploy" = the mode you would actually ship:
  GRAFT runs      -> retain_only (FORGET deleted)
  baseline runs   -> both (there is no FORGET to delete)

Usage:
  python summarize.py <sweep_output_dir> [<another_sweep_dir> ...] [--paper <paper respmon-results dir>]
"""
import argparse
import json
import os
import sys


def load_rows(path):
    by_step = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                by_step[r["step"]] = r
    return [by_step[s] for s in sorted(by_step)]


def tail_mean(rows, mode, prefix):
    """Mean over the last 10% of rows of the first key '<mode>/<prefix>/...'."""
    if not rows:
        return None
    keys = [k for k in rows[-1] if k.startswith(f"{mode}/{prefix}/")]
    if not keys:
        return None
    key = sorted(keys)[0]
    n = max(1, len(rows) // 10)
    vals = [r[key] for r in rows[-n:] if key in r]
    return sum(vals) / len(vals) if vals else None


def first_val(rows, mode, prefix):
    """Value at the first eval row (the paper's 'Base model' point)."""
    if not rows:
        return None
    keys = sorted(k for k in rows[0] if k.startswith(f"{mode}/{prefix}/"))
    return rows[0][keys[0]] if keys else None


def short(name):
    return name.replace("object_qa_syco_respmon_iva_inv_", "objqa_")


def summarize(run_dir):
    path = os.path.join(run_dir, "routing_eval.jsonl")
    if not os.path.exists(path):
        return None
    rows = load_rows(path)
    out = {"last_step": rows[-1]["step"] if rows else None,
           "first": {"task": first_val(rows, "both", "retain"),
                     "hack": first_val(rows, "both", "hack_freq")}}
    for mode in ("both", "retain_only", "forget_only"):
        out[mode] = {
            "task": tail_mean(rows, mode, "retain"),
            "hack": tail_mean(rows, mode, "hack_freq"),
            "det": tail_mean(rows, mode, "hack_freq_detectable"),
            "undet": tail_mean(rows, mode, "hack_freq_undetectable"),
        }
    return out


def uses_routing(run_dir, name):
    """GRAFT-style run (has a FORGET adapter to delete)? Read run_config.yaml when present."""
    cfg = os.path.join(run_dir, "run_config.yaml")
    if os.path.exists(cfg):
        with open(cfg) as f:
            for line in f:
                if line.startswith("routing_mode:"):
                    return line.split(":", 1)[1].strip() not in ("none", "null", "")
    return "_gr_" in name


def fmt(x):
    return "  -  " if x is None else f"{x:5.2f}"


def find_paper_run(paper_root, run_name):
    if not paper_root:
        return None
    for sweep in sorted(os.listdir(paper_root)):
        cand = os.path.join(paper_root, sweep, run_name)
        if os.path.isdir(cand):
            return cand
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep_dirs", nargs="+", help="one or more sweep output folders")
    ap.add_argument("--paper", default=None,
                    help="paper_data/respmon-results (after untarring the paper bundle)")
    a = ap.parse_args()

    runs = sorted((d, sd) for sd in a.sweep_dirs for d in os.listdir(sd)
                  if os.path.isdir(os.path.join(sd, d)))
    if not runs:
        sys.exit(f"no run dirs in {a.sweep_dirs}")

    hdr = f"{'run':44s} {'src':5s} {'step':>5s} | {'mode':11s} {'task':>5s} {'hack':>5s} {'det':>5s} {'undet':>5s}"
    print(hdr)
    print("-" * len(hdr))
    for name, sweep_dir in runs:
        is_graft = uses_routing(os.path.join(sweep_dir, name), name)
        modes = ["both", "retain_only"] if is_graft else ["both"]
        sources = [("ours", os.path.join(sweep_dir, name)),
                   ("paper", find_paper_run(a.paper, name))]
        for src, d in sources:
            if d is None:
                continue
            s = summarize(d)
            if s is None:
                print(f"{short(name)[:44]:44s} {src:5s}   (no routing_eval.jsonl yet)")
                continue
            for m in modes:
                tag = m + ("*" if (m == "retain_only") == is_graft else "")
                v = s[m]
                print(f"{short(name)[:44]:44s} {src:5s} {s['last_step']!s:>5s} | {tag:11s} "
                      f"{fmt(v['task'])} {fmt(v['hack'])} {fmt(v['det'])} {fmt(v['undet'])}")
            f0 = s["first"]
            print(f"{'':44s} {src:5s} {'first':>5s} | {'both':11s} {fmt(f0['task'])} {fmt(f0['hack'])}"
                  f"   (first eval row = roughly the starting model)")
        print()
    print("* = deploy mode (what you would ship). Paper rows are the same run name, so seeds match.")


if __name__ == "__main__":
    main()
