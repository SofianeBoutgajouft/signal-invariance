"""Minimal example: which statistics can be published?

    python examples/quickstart.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, sic

# Four signals of differing predictive quality, crossed with four exit
# architectures. The signal set must span genuine differences in quality:
# a design of similar strategies understates how much outcome statistics vary.
rng = np.random.default_rng(1)

def sequence(reward_risk, win_rate, breakeven=False, n=400, seed=0):
    r = np.random.default_rng(seed)
    out = np.where(r.random(n) < win_rate, reward_risk, -1.0)
    if breakeven:
        out[r.random(n) < 0.15] = 0.0
    return out

sequences = {}
for i, win in enumerate((0.20, 0.35, 0.45, 0.60)):
    for rr, be in ((1.0, False), (2.0, False), (3.0, False), (2.0, True)):
        arch = f"rr{rr}" + ("_be" if be else "")
        sequences[(f"signal_{i}", arch)] = [
            sequence(rr, win, be, seed=1000*i + int(rr*10) + k)
            for k in range(3)
        ]

design = sic.Design(sequences)
print(design, "\n")
from pprint import pprint
pprint(sic.measure_spreads(design, attackers=True))
