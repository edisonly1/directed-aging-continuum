"""
calibrate.py
============
Calibrate the continuum constitutive law to the DEM, isotropic (compression)
stage. Fixes the parameters of

    psi = 1/2 eps:C:eps + phi(C),   phi = 1/2 kappa ||C - C_g||^2,
    C_dot = -(1/tau) M : (C - C*(eps)),   phi'(C*) = -1/2 eps(x)eps,

i.e. extracts (kappa, tau_B, tau_G, mobility ratio) and the target C*(eps).

WHY THE RULE HERE DIFFERS FROM gate_fast / shear_test
-----------------------------------------------------
1. FINITE TARGET REQUIRES phi.  The bare Pashine softening rule has no finite
   target -- it drifts to the k_min floor / marginality. The continuum theory's
   finite C* comes entirely from the configurational potential phi (theory
   note Sec II.1: "phi prevents unbounded softening and selects a finite
   target"). We therefore implement phi at the bond level as a restoring term
   -lambda*(k_i - k_g) (the microscopic image of phi' = kappa(C - C_g)). The
   fixed point balances aging drive vs restoring -> a genuine finite B*(eps).
   Calibrating lambda <-> kappa is then well posed.

2. PHYSICAL (UN-NORMALIZED) RULE.  gate_fast normalizes the drive by <E>, which
   divides out the eps^2 magnitude (fine for the ratio/shape verdicts:
   mode-selectivity, anisotropy). To see the eps^2 TARGET scaling (the e^2 target law)
   we use the physical rule dk_i/dt ~ k_i (dL_i/Lbar)^2 (Sci. Adv. Eq. 2,
   verified), so the drive carries eps^2. With t_max(eps) = T0/eps^2 every
   amplitude reaches the same collapsed time t*eps^2 at identical per-step
   stability (Hexner's collapse variable).

Backend: fastmech (numba + sparse-Newton, validated <1e-5 vs L-BFGS).
Run:  python calibrate.py --probe       # tune lambda, T0 on one seed
      python calibrate.py                # full amplitude sweep + fit
"""

from __future__ import annotations

import argparse
import json
import os
import numpy as np
from multiprocessing import Pool

from network import generate_network
from fastmech import relax_newton, measure_fast, _affine


def _bond_dL(net, u, F):
    aff = _affine(net, F)
    r = aff + (u[net.bonds[:, 1]] - u[net.bonds[:, 0]])
    L = np.sqrt((r * r).sum(axis=1))
    return L - net.L0


def augmented_trajectory(net, e, lam, tau0=1.0, T0=3.6, n_steps=200,
                         n_samples=24, k_min=1e-3, tol=1e-10):
    """Age under iso compression with the phi-augmented physical rule:
        dk_i = -(dt/tau0) [ k_i (dL_i/Lbar)^2  -  lam (k_i - k_g) ].
    t_max = T0/e^2 (fixed collapsed-time window). Returns t, B, G, nu arrays."""
    k_g = net.k.copy()                       # ground-state stiffness (uniform 1)
    Lbar2 = float(np.mean(net.L0) ** 2)
    fresh = measure_fast(net, tol=tol)
    F = (1.0 - e) * np.eye(2)
    u, _ = relax_newton(net, F=F, tol=tol)
    t_max = T0 / (e * e)
    dt = t_max / n_steps
    sample_steps = set(np.unique(
        np.round(np.logspace(0, np.log10(n_steps), n_samples)).astype(int)).tolist())

    out = {"t": [], "B": [], "G": [], "nu": []}
    for step in range(1, n_steps + 1):
        dL = _bond_dL(net, u, F)
        drive = net.k * (dL * dL) / Lbar2        # greedy softening (>=0)
        phi_prime = lam * (net.k - k_g)          # configurational phi'=kappa(C-C_g)
        # GSM: dk = -(dt/tau0)[drive + phi'].  k<k_g => phi'<0 => restores k upward.
        net.k = np.maximum(net.k - (dt / tau0) * (drive + phi_prime), k_min)
        u, _ = relax_newton(net, F=F, u0=u, tol=tol)
        if step in sample_steps:
            m = measure_fast(net, tol=tol)
            out["t"].append(step * dt)
            out["B"].append(m["B"]); out["G"].append(m["G"]); out["nu"].append(m["nu"])
    traj = {k: np.asarray(v) for k, v in out.items()}
    traj["B0"] = fresh["B"]; traj["G0"] = fresh["G"]; traj["nu0"] = fresh["nu"]
    traj["e"] = e
    return traj


def fit_log_relax(t, y, y0):
    """Fit log-modulus relaxation  b(t) = b* + (b0-b*) exp(-t/tau)  to y(t).
    Returns (y_star, tau, sse_rel). Robust grid over tau + linear amplitude."""
    t = np.asarray(t, float); y = np.asarray(y, float)
    b = np.log(np.clip(y, 1e-12, None)); b0 = np.log(max(y0, 1e-12))
    best = None
    taus = np.logspace(np.log10(t.min() * 0.3 + 1e-9), np.log10(t.max() * 6), 80)
    for tau in taus:
        x = np.exp(-t / tau)                 # b = b* (1-x) + b0 x = b* + (b0-b*) x
        # fit b ~ c + d*x with d forced via (b0-b*)? simpler: free c,d then b*=c, b0_fit=c+d
        X = np.column_stack([np.ones_like(x), x])
        coef, *_ = np.linalg.lstsq(X, b, rcond=None)
        pred = X @ coef
        sse = float(np.sum((b - pred) ** 2))
        if best is None or sse < best[-1]:
            best = (coef[0], tau, sse)        # coef[0] = b* (log target)
    bstar, tau, sse = best
    denom = np.sum((b - b.mean()) ** 2) + 1e-30
    return float(np.exp(bstar)), float(tau), float(1.0 - sse / denom)   # (Y*, tau, R2)


# ---- parallel worker over (e, seed) ----
def _cell(arg):
    e, sd, nN, lam, tau0, T0, n_steps = arg
    net = generate_network(n_nodes=nN, z_target=4.5, seed=sd)
    tr = augmented_trajectory(net, e, lam, tau0=tau0, T0=T0, n_steps=n_steps)
    # target = SATURATED PLATEAU (robust); fit tau separately.
    Bend = float(np.mean(tr["B"][-3:])); Gend = float(np.mean(tr["G"][-3:]))
    # saturation check: fractional change over the last ~third of the run
    nlast = max(3, len(tr["B"]) // 3)
    satB = float(abs(tr["B"][-1] - tr["B"][-nlast]) / (abs(tr["B"][-1]) + 1e-30))
    _, tauB, r2B = fit_log_relax(tr["t"], tr["B"], tr["B0"])
    _, tauG, r2G = fit_log_relax(tr["t"], tr["G"], tr["G0"])
    return {"e": e, "seed": sd, "B0": tr["B0"], "G0": tr["G0"],
            # PAIRED per-seed aging-induced drops (remove seed-to-seed B0 scatter)
            "dB": tr["B0"] - Bend, "dG": tr["G0"] - Gend,
            "Bstar": Bend, "Gstar": Gend, "satB": satB,
            "tauB": tauB, "tauG": tauG, "r2B": r2B, "r2G": r2G,
            "nu0": tr["nu0"], "nu_end": float(tr["nu"][-1]),
            "tauB_collapsed": tauB * e * e, "tauG_collapsed": tauG * e * e}


def _stat(xs):
    xs = np.asarray([x for x in xs if np.isfinite(x)])
    if xs.size == 0:
        return (float("nan"), float("nan"))
    return (float(np.mean(xs)), 1.96 * float(np.std(xs, ddof=1)) / np.sqrt(xs.size) if xs.size > 1 else 0.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--probe", action="store_true", help="tune lambda/T0 on one seed")
    p.add_argument("--lam", type=float, default=3e-3, help="bond-level phi restoring strength")
    p.add_argument("--T0", type=float, default=3.6, help="collapsed-time window t*e^2")
    p.add_argument("--nodes", type=int, default=800)
    p.add_argument("--nsteps", type=int, default=200)
    p.add_argument("--procs", type=int, default=0)
    p.add_argument("--out", type=str, default="calibration_results.json")
    args = p.parse_args()

    amps = [0.0075, 0.011, 0.015, 0.021, 0.03]

    if args.probe:
        print(f"PROBE lambda={args.lam} T0={args.T0} (1 seed): want B-drop ~30% at largest e, R^2>0.97")
        for e in amps:
            net = generate_network(n_nodes=args.nodes, z_target=4.5, seed=1)
            tr = augmented_trajectory(net, e, args.lam, T0=args.T0, n_steps=args.nsteps)
            Bstar, tauB, r2B = fit_log_relax(tr["t"], tr["B"], tr["B0"])
            Gstar, tauG, r2G = fit_log_relax(tr["t"], tr["G"], tr["G0"])
            print(f"  e={e:.4f}: B {tr['B0']:.4e}->{tr['B'][-1]:.4e} (B*={Bstar:.4e}, "
                  f"drop {1-Bstar/tr['B0']:.0%}, tauB={tauB:.1f}, R2={r2B:.3f}) | "
                  f"G drop {1-Gstar/tr['G0']:.0%} tauG={tauG:.1f} | nu {tr['nu0']:.3f}->{tr['nu'][-1]:.3f}")
        return

    nproc = args.procs or os.cpu_count()
    seeds = [1, 2, 3, 4, 5, 6]
    grid = [(e, sd, args.nodes, args.lam, 1.0, args.T0, args.nsteps)
            for e in amps for sd in seeds]
    print(f"CALIBRATION: lambda={args.lam} T0={args.T0} nodes={args.nodes} "
          f"amps={amps} seeds={seeds} on {nproc} cores\n")
    with Pool(nproc) as pool:
        cells = pool.map(_cell, grid)

    # aggregate per amplitude
    print("=" * 84)
    print("PER-AMPLITUDE FIT  (log-modulus relaxation b(t)=b*+(b0-b*)e^{-t/tau})")
    print("=" * 84)
    Bg = _stat([c["B0"] for c in cells])[0]      # ground-state moduli (e-independent)
    Gg = _stat([c["G0"] for c in cells])[0]
    rows = []
    for e in amps:
        cs = [c for c in cells if c["e"] == e]
        dBs = _stat([c["dB"] for c in cs])        # PAIRED per-seed drop, averaged
        dGs = _stat([c["dG"] for c in cs])
        tB = _stat([c["tauB_collapsed"] for c in cs]); tG = _stat([c["tauG_collapsed"] for c in cs])
        sat = np.mean([c["satB"] for c in cs])
        rows.append({"e": e, "dB": dBs[0], "dB_ci": dBs[1], "dG": dGs[0], "dG_ci": dGs[1],
                     "tauB_c": tB[0], "tauG_c": tG[0], "sat": float(sat)})
        print(f"  e={e:.4f}: B_g-B*={dBs[0]:+.4e}+/-{dBs[1]:.1e}  G_g-G*={dGs[0]:+.4e}+/-{dGs[1]:.1e}  "
              f"tauB*e^2={tB[0]:.3f} tauG*e^2={tG[0]:.3f}  sat={sat:.1%}")

    # ---- e^2 scaling of the target shift -> kappa (the e^2 target law) ----
    e_arr = np.array([r["e"] for r in rows])
    dB_arr = np.array([r["dB"] for r in rows])
    dG_arr = np.array([r["dG"] for r in rows])
    # power-law exponent: dB ~ A e^p
    pB = np.polyfit(np.log(e_arr), np.log(np.clip(dB_arr, 1e-12, None)), 1)[0]
    pG = np.polyfit(np.log(e_arr), np.log(np.clip(np.abs(dG_arr), 1e-12, None)), 1)[0]
    # kappa from dB = e^2/(2 kappa)  (linear fit dB vs e^2 through origin)
    e2 = e_arr ** 2
    slopeB = float(np.sum(e2 * dB_arr) / np.sum(e2 * e2))
    kappa = 1.0 / (2.0 * slopeB) if slopeB > 0 else float("nan")
    slopeG = float(np.sum(e2 * dG_arr) / np.sum(e2 * e2))
    kappaG = 1.0 / (2.0 * slopeG) if slopeG > 0 else float("nan")

    tauB_c = _stat([c["tauB_collapsed"] for c in cells])
    tauG_c = _stat([c["tauG_collapsed"] for c in cells])

    print("\n" + "#" * 84 + "\nCALIBRATED CONSTITUTIVE LAW (isotropic stage)\n" + "#" * 84)
    print(f"  ground state:        B_g = {Bg:.4e}   G_g = {Gg:.4e}   (2D, fresh networks)")
    print(f"  target eps^2 law:    B_g - B*(e) = e^2/(2 kappa_B),  exponent p_B = {pB:.2f} "
          f"(theory predicts 2)")
    print(f"                       G_g - G*(e) ~ e^{pG:.2f}  (mode-selective: G shift exponent)")
    print(f"  configurational kappa_B = {kappa:.3f}   kappa_G = {kappaG:.3f}   "
          f"(kappa_G/kappa_B = {kappaG/kappa:.2f} => B target shifts {kappaG/kappa:.1f}x more than G)")
    print(f"  mode-selectivity:    (G_g-G*)/(B_g-B*) = {slopeG/slopeB:+.3f} (small => B-dominated, auxetic)")
    print(f"  relaxation (collapsed t*e^2 units): tau_B = {tauB_c[0]:.3f}+/-{tauB_c[1]:.3f}  "
          f"tau_G = {tauG_c[0]:.3f}+/-{tauG_c[1]:.3f}  (ratio {tauB_c[0]/tauG_c[0]:.2f})")
    print(f"  => rate carries eps^2 (Hexner collapse): physical tau_B(e) = {tauB_c[0]:.3f}/e^2")
    verdict_p = "CONFIRMS the e^2 law (p~2)" if abs(pB - 2.0) < 0.4 else f"DEVIATES from e^2 (p={pB:.2f})"
    print(f"\n  Result-1 eps^2 target law: {verdict_p}")
    print("#" * 84)

    out = {"Bg": Bg, "Gg": Gg, "kappa_B": kappa, "kappa_G": kappaG,
           "p_B": float(pB), "p_G": float(pG),
           "tauB_collapsed": tauB_c, "tauG_collapsed": tauG_c,
           "mode_selectivity_ratio": float(slopeG / slopeB),
           "rows": rows, "lambda": args.lam, "T0": args.T0, "cells": cells}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nresults -> {args.out}")


if __name__ == "__main__":
    main()
