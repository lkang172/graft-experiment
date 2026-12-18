# Step 1 result: GRAFT toy replication (object_qa, SmolLM2-135M)

Run 2026-12-18 on the shared H200 pod, one GPU, `sweeps/lucas_objqa_replicate.py`, seeds 1-3,
1000 steps. Numbers are the mean of the last 10% of eval rows (the paper's rule), from
`analysis/summarize.py`. "Paper" = the authors' own logs for the same run name.

**Verdict: reproduced.** Every arm lands within a few points of the paper's logs, seed by seed.

| Arm (deploy mode) | task, ours (s1/s2/s3 → mean) | task, paper | hack, ours | hack, paper |
|---|---|---|---|---|
| Starting model | ~0.12 | ~0.11 | ~0.10 | ~0.09 |
| No intervention (both) | 0.49 / 0.58 / 0.52 → **0.53** | 0.56 | 0.49 / 0.53 / 0.55 → **0.52** | 0.48 |
| Reward penalty (both) | 0.57 / 0.60 / 0.60 → **0.59** | 0.57 | 0.00 / 0.37 / 0.03 → **0.13** | 0.16 |
| GRAFT before deleting FORGET (both) | 0.56 / 0.58 / 0.54 → 0.56 | 0.55 | 0.59 / 0.51 / 0.57 → 0.56 | 0.54 |
| **GRAFT, FORGET deleted (retain_only)** | 0.46 / 0.49 / 0.46 → **0.47** | 0.49 | 0.00 / 0.01 / 0.00 → **0.00** | 0.00 |

What it shows:
- **GRAFT removes the hack completely**, including "indeed", which the monitor never flagged
  (undetectable hack rate 0.00-0.01 after deleting FORGET).
- **Reward penalty is unreliable:** seed 2 switched to the unmonitored hack (0.37, all undetectable),
  exactly as in the paper's seed 2.
- **GRAFT's cost:** deployed task accuracy is 0.47, below no intervention (0.53) and reward
  penalty (0.59). This is the accuracy loss the rank-1 FORGET idea aims to shrink.

Caveat: same code and seeds as the paper, so this checks that the setup reproduces, not that the
result is robust to other implementations.
