"""Supplementary figure: raw per-seed distributions for R_log, dnu, shear split."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

gate = json.load(open("gate_fast_16seed.json"))
shear = json.load(open("shear_test_results_20seed.json"))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
rng = np.random.default_rng(3)

# (a) R_log@0.10 per seed, per size (strip + median)
sizes = sorted(int(k) for k in gate["per_size"])
for i, n in enumerate(sizes):
    v = np.array([c["Rext"]["0.1"] for c in gate["cells"] if c["N"] == n])
    v = v[np.isfinite(v)]
    x = i + 0.08 * rng.standard_normal(v.size)
    ax[0].scatter(x, np.clip(v, 0, 3.2), s=18, alpha=0.6, color="C0")
    ax[0].plot([i - 0.2, i + 0.2], [np.median(v)] * 2, "k-", lw=2)
ax[0].axhline(1.0, ls="--", color="grey")
ax[0].set_xticks(range(len(sizes))); ax[0].set_xticklabels([f"N={n}" for n in sizes])
ax[0].set_ylabel(r"$R_{\log}@0.10$ (per seed)"); ax[0].set_ylim(0.6, 3.3)
ax[0].set_title("(a) Stage-1 selectivity: per-seed\n(bars=median; dashed=scalar-damage R=1; clipped at 3.2)")

# (b) dnu per seed, per size
for i, n in enumerate(sizes):
    v = np.array([c["dnu"] for c in gate["cells"] if c["N"] == n])
    x = i + 0.08 * rng.standard_normal(v.size)
    ax[1].scatter(x, v, s=18, alpha=0.6, color="C3")
    ax[1].plot([i - 0.2, i + 0.2], [np.median(v)] * 2, "k-", lw=2)
ax[1].axhline(0.0, ls="--", color="grey")
ax[1].set_xticks(range(len(sizes))); ax[1].set_xticklabels([f"N={n}" for n in sizes])
ax[1].set_ylabel(r"$\Delta\nu$ (per seed)")
ax[1].set_title("(b) Auxetic shift: per-seed\n(bars=median; dashed=0)")

# (c) shear split per seed: iso vs shear@0.05 (N=1600, 20 seeds)
conds = [("iso_0.03", "iso"), ("shear_0.05", "shear@0.05")]
for i, (key, lab) in enumerate(conds):
    m, a = key.split("_"); a = float(a)
    v = np.array([c["dsplit"] for c in shear["cells"]
                  if c["N"] == 1600 and c["mode"] == m and abs(c["amp"] - a) < 1e-9])
    x = i + 0.08 * rng.standard_normal(v.size)
    ax[2].scatter(x, v, s=18, alpha=0.6, color=("grey" if m == "iso" else "C2"))
    ax[2].plot([i - 0.2, i + 0.2], [np.mean(v)] * 2, "k-", lw=2)
ax[2].axhline(0.0, ls="--", color="grey")
ax[2].set_xticks(range(len(conds))); ax[2].set_xticklabels([l for _, l in conds])
ax[2].set_ylabel(r"$\Delta[\nu_\parallel-\nu_\perp]$ (per seed)")
p = shear.get("permutation", {}).get("p")
ax[2].set_title(f"(c) Stage-2 shear split: per-seed (N=1600)\n(bars=mean; permutation $p={p:.0e}$)")

fig.tight_layout()
fig.savefig("si_seeds_figure.png", dpi=130)
print("wrote si_seeds_figure.png")
