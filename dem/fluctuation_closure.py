"""
fluctuation_closure.py
======================
Test whether the finite selectivity ratio R_log is QUANTITATIVELY explained by
the bond-level fluctuation structure (turning "empirical proxy" into a derived,
validated prediction).

By the envelope theorem, bond i's leading contribution to a modulus equals the
elastic energy it stores under the corresponding relaxed probe deformation:
  b_i ~ (dL_i^vol)^2   (contribution to bulk modulus B),
  g_i ~ (dL_i^shear)^2 (contribution to shear modulus G).
Under energy-proportional aging, dk_i ~ -E_i^train ~ -(dL_i^train)^2. To first
order the trained modulus changes are
  dB ~ -sum_i b_i E_i^train,   dG ~ -sum_i g_i E_i^train,
so the predicted selectivity ratio (computed entirely from the FRESH network) is
  R_pred = [ (sum_i (dL_i^vol)^2 (dL_i^train)^2)/B ]
           / [ (sum_i (dL_i^shear)^2 (dL_i^train)^2)/G + eta ].
We correlate R_pred against the independently MEASURED small-extent R_log.
"""
from __future__ import annotations
import json, os
import numpy as np
from multiprocessing import Pool
from scipy import stats
from network import generate_network
from fastmech import relax_newton, measure_fast, _affine
from gate_fast import aging_trajectory_fast
from gate_production import r_log_at_extents


def _dL(net, u, F):
    aff = _affine(net, F)
    r = aff + (u[net.bonds[:, 1]] - u[net.bonds[:, 0]])
    return np.sqrt((r * r).sum(axis=1)) - net.L0


def _cell(arg):
    sd, nN, e = arg
    net = generate_network(n_nodes=nN, z_target=4.5, seed=sd)
    m = measure_fast(net); B, G = m["B"], m["G"]
    I = np.eye(2); d = 1e-2
    # relaxed probe deformations on the FRESH network
    uv, _ = relax_newton(net, F=(1 + d) * I); dLv = _dL(net, uv, (1 + d) * I)
    Fs = np.array([[1.0, d], [d, 1.0]]); us, _ = relax_newton(net, F=Fs); dLs = _dL(net, us, Fs)
    Ft = (1 - e) * I; ut, _ = relax_newton(net, F=Ft); dLt = _dL(net, ut, Ft)
    bvol = dLv ** 2; gshear = dLs ** 2; Etrain = dLt ** 2
    num = np.sum(bvol * Etrain) / B
    den = np.sum(gshear * Etrain) / G + 1e-12
    R_pred = num / den
    # independently MEASURED small-extent R_log (actual aging)
    tr = aging_trajectory_fast(net, mode="iso", amp=0.02, t_max=60.0, n_steps=240, alpha=0.05)
    res, _, _, _ = r_log_at_extents(tr, (0.1,))
    R_meas = res[0.1][0] if res[0.1] is not None else float("nan")
    return {"seed": sd, "R_pred": float(R_pred), "R_meas": float(R_meas)}


def main():
    seeds = list(range(1, 17))
    grid = [(s, 800, 0.03) for s in seeds]
    print(f"FLUCTUATION CLOSURE: predicted vs measured R_log, {len(seeds)} seeds, N=800\n")
    with Pool(os.cpu_count()) as pool:
        cells = pool.map(_cell, grid)
    Rp = np.array([c["R_pred"] for c in cells])
    Rm = np.array([c["R_meas"] for c in cells])
    ok = np.isfinite(Rp) & np.isfinite(Rm)
    Rp, Rm = Rp[ok], Rm[ok]
    pear, pp = stats.pearsonr(Rp, Rm)
    spear, sp = stats.spearmanr(Rp, Rm)
    print("=" * 60)
    print(f"  predicted R_log: mean {Rp.mean():.2f}  range [{Rp.min():.2f},{Rp.max():.2f}]")
    print(f"  measured  R_log: mean {Rm.mean():.2f}  range [{Rm.min():.2f},{Rm.max():.2f}]")
    print(f"  Pearson r  = {pear:+.2f} (p={pp:.2g})")
    print(f"  Spearman r = {spear:+.2f} (p={sp:.2g})")
    print("\n  => a positive correlation means the finite R_log is quantitatively")
    print("     tracked by the bond-level (deviatoric-fluctuation) structure of the")
    print("     fresh network, i.e. the second-moment closure is predictive.")
    json.dump({"pearson_r": float(pear), "pearson_p": float(pp),
               "spearman_r": float(spear), "spearman_p": float(sp),
               "R_pred_mean": float(Rp.mean()), "R_meas_mean": float(Rm.mean()),
               "cells": cells}, open("fluctuation_closure_results.json", "w"), indent=2, default=float)
    print("\nresults -> fluctuation_closure_results.json")


if __name__ == "__main__":
    main()
