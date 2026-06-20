"""
calib_smallstrain.py
====================
Strengthen the quadratic-at-small-strain evidence: denser
small-strain amplitudes + more seeds, and the diagnostic ratio (B_g-B*)/eps^2
vs eps^2. If the law is quadratic at small strain with saturation, this ratio
approaches a constant (= 1/2 kappa_B) as eps -> 0 and rolls off at larger eps.
"""
from __future__ import annotations
import json, os
import numpy as np
from multiprocessing import Pool
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from network import generate_network
from calibrate import augmented_trajectory


def _cell(arg):
    e, sd = arg
    net = generate_network(n_nodes=800, z_target=4.5, seed=sd)
    tr = augmented_trajectory(net, e, lam=2e-3, tau0=1.0, T0=4.0, n_steps=200)
    Bend = float(np.mean(tr["B"][-3:]))
    return {"e": e, "seed": sd, "dB": tr["B0"] - Bend}


def _stat(xs):
    xs = np.asarray(xs)
    return float(np.mean(xs)), 1.96 * float(np.std(xs, ddof=1)) / np.sqrt(xs.size)


def main():
    amps = [0.004, 0.005, 0.006, 0.0075, 0.009, 0.011, 0.015, 0.021, 0.03]
    seeds = list(range(1, 11))
    grid = [(e, s) for e in amps for s in seeds]
    print(f"small-strain calibration: {len(amps)} amplitudes x {len(seeds)} seeds "
          f"on {os.cpu_count()} cores\n")
    with Pool(os.cpu_count()) as pool:
        cells = pool.map(_cell, grid)
    e = np.array(amps)
    dB = np.array([_stat([c["dB"] for c in cells if c["e"] == a])[0] for a in amps])
    dBci = np.array([_stat([c["dB"] for c in cells if c["e"] == a])[1] for a in amps])
    ratio = dB / e**2
    ratio_ci = dBci / e**2
    print("=" * 60)
    print("  e        B_g-B*         (B_g-B*)/e^2")
    print("=" * 60)
    for i, a in enumerate(amps):
        print(f"  {a:.4f}   {dB[i]:.4e}    {ratio[i]:.1f} +/- {ratio_ci[i]:.1f}")
    # small-strain plateau = mean of 4 smallest amplitudes
    plateau = float(np.mean(ratio[:4])); kappa = 1.0 / (2 * plateau)
    print(f"\n  small-strain plateau (B_g-B*)/e^2 -> {plateau:.1f}  => kappa_B = {kappa:.4f}")
    print(f"  ratio at largest e = {ratio[-1]:.1f} (rolled off by "
          f"{100*(1-ratio[-1]/plateau):.0f}% => saturation)")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].errorbar(e**2, dB, yerr=dBci, fmt="o", capsize=3, color="C3")
    xx = np.linspace(0, (e**2).max(), 50)
    ax[0].plot(xx, plateau * xx, "k--", lw=1, label=r"small-strain $\propto\epsilon^2$")
    ax[0].set_xlabel(r"$\epsilon^2$"); ax[0].set_ylabel(r"$B_g-B^*$"); ax[0].legend(fontsize=8)
    ax[0].set_title("(a) target shift vs $\\epsilon^2$")
    ax[1].errorbar(e**2, ratio, yerr=ratio_ci, fmt="o-", capsize=3, color="C0")
    ax[1].axhline(plateau, ls="--", color="grey", label=f"plateau ~ {plateau:.0f}")
    ax[1].set_xlabel(r"$\epsilon^2$"); ax[1].set_ylabel(r"$(B_g-B^*)/\epsilon^2$")
    ax[1].set_title("(b) ratio: constant at small $\\epsilon$, rolls off (saturation)")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig("calib_smallstrain.png", dpi=130)
    json.dump({"amps": amps, "dB": dB.tolist(), "ratio": ratio.tolist(),
               "plateau": plateau, "kappa_B": kappa}, open("calib_smallstrain_results.json", "w"),
              indent=2, default=float)
    print("\nfigure -> calib_smallstrain.png ; results -> calib_smallstrain_results.json")


if __name__ == "__main__":
    main()
