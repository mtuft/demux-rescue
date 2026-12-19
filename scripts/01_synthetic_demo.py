"""End-to-end demo on synthetic data: simulate, degrade (simulated negatives), baseline, plot.

Run:  python scripts/01_synthetic_demo.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from demux_rescue.baselines import max_margin_call, top_two
from demux_rescue.evaluate import composition, risk_coverage
from demux_rescue.simulate import degrade_hto, simulate_hto

out = Path("results")
out.mkdir(exist_ok=True)

hto, truth = simulate_hto(n_cells=5000, seed=1)
degraded, mask = degrade_hto(hto, keep_fraction=0.1, cell_fraction=0.3, seed=2)
is_singlet = (truth != "doublet").to_numpy()

rows = []
fig, ax = plt.subplots(figsize=(5, 4))
for name, data in [("clean", hto), ("degraded", degraded)]:
    calls = max_margin_call(data)
    comp = composition(calls["call"])
    called_donor = calls["call"].str.startswith("HTO_")
    correct = calls["call"] == truth
    rows.append(
        {
            "condition": name,
            "pct_singlet": comp["singlet"],
            "pct_doublet": comp["doublet"],
            "pct_negative": comp["negative"],
            "precision_of_assigned": round(correct[called_donor].mean(), 3),
            "recall_true_singlets": round(correct[is_singlet].mean(), 3),
        }
    )
    idx, top, second = top_two(data)
    pred = np.array(data.columns)[idx]
    conf = np.log((top + 1.0) / (second + 1.0))
    rc = risk_coverage(conf[is_singlet], pred[is_singlet] == truth.to_numpy()[is_singlet])
    ax.plot(rc["coverage"], rc["accuracy"], label=name)

summary = pd.DataFrame(rows)
print(summary.to_string(index=False))
neg_in_degraded = (max_margin_call(degraded)["call"][mask] == "negative").mean()
print(f"\nFraction of degraded cells now called negative: {neg_in_degraded:.2f}")
print("These cells still have known identity: they are your simulated negatives.")

ax.set_xlabel("Coverage (fraction of singlets assigned)")
ax.set_ylabel("Accuracy of assigned cells")
ax.set_title("Risk-coverage: HTO max/second-max")
ax.legend()
fig.tight_layout()
fig.savefig(out / "risk_coverage.png", dpi=150)
summary.to_csv(out / "synthetic_summary.csv", index=False)
print(f"\nSaved results to {out}/")
