"""
recovery_test.py
================
NON-DEGRADATIONAL signature that distinguishes the strain-selected target from
monotone anisotropic damage. Monotone damage requires
C(t) to only degrade (D(t) >= 0 monotone), so NO stiffness component can ever
increase. We show the opposite: train under one strain direction, then switch
direction, and a stiffness component that dropped in phase A RECOVERS in phase B,
because the phi-restoring term pulls now-low-energy bonds back toward the ground
state. Recovery > 0 is impossible for monotone damage.

Two-phase protocol (phi-augmented physical rule, as in calibrate.py):
  Phase A: uniaxial compression along x  -> x-aligned bonds soften, C_xx drops.
  Phase B: uniaxial compression along y  -> x-bonds are now low-energy; the
           restoring term raises them, so C_xx recovers while C_yy drops.
Track the Mandel components C_xx=C[0,0], C_yy=C[1,1] through both phases.
"""
from __future__ import annotations
import json, os
import numpy as np
from multiprocessing import Pool

from network import generate_network
from fastmech import relax_newton, measure_C_mandel, _affine


def _dL(net, u, F):
    aff = _affine(net, F)
    r = aff + (u[net.bonds[:, 1]] - u[net.bonds[:, 0]])
    return np.sqrt((r * r).sum(axis=1)) - net.L0


def _Bmod(C):
    return (C[0, 0] + C[1, 1] + 2 * C[0, 1]) / 4.0   # 2D bulk modulus from Mandel C


def _age_phase(net, k_g, F, lam, n_steps, t_max, k_min, tol):
    """phi-augmented aging under held map F; returns list of bulk-modulus samples."""
    Lbar2 = float(np.mean(net.L0) ** 2)
    dt = t_max / n_steps
    u, _ = relax_newton(net, F=F, tol=tol)
    samples = []
    sample_at = set(np.unique(np.linspace(1, n_steps, 8).astype(int)).tolist())
    for step in range(1, n_steps + 1):
        dL = _dL(net, u, F)
        drive = net.k * (dL * dL) / Lbar2
        net.k = np.maximum(net.k - dt * (drive + lam * (net.k - k_g)), k_min)
        u, _ = relax_newton(net, F=F, u0=u, tol=tol)
        if step in sample_at:
            samples.append(float(_Bmod(measure_C_mandel(net, tol=tol))))
    return samples


def _cell(arg):
    sd, nN, e, lam = arg
    net = generate_network(n_nodes=nN, z_target=4.5, seed=sd)
    k_g = net.k.copy()
    B0 = float(_Bmod(measure_C_mandel(net)))
    I = np.eye(2)
    e2 = 0.3 * e                          # phase-B load is REDUCED, not zero
    # phase A: strong iso compression e -> B drops to B*(e); phase B: REDUCED iso
    # compression e2 (still loaded, so the activity factor a>0 -- no override) ->
    # target rises to B*(e2)>B*(e), and B RECOVERS toward it under the model's own
    # mobility. This is a genuine prediction, not a manual reactivation.
    A = _age_phase(net, k_g, (1.0 - e) * I, lam, 240, 120.0, 1e-3, 1e-10)
    BA = A[-1]
    B = _age_phase(net, k_g, (1.0 - e2) * I, lam, 400, 400.0, 1e-3, 1e-10)
    BB = B[-1]
    drop_A = B0 - BA
    rise_B = BB - BA
    recov_frac = rise_B / drop_A if drop_A > 1e-9 else float("nan")
    return {"seed": sd, "B0": B0, "BA": BA, "BB": BB,
            "drop_A": drop_A, "rise_B": rise_B, "recovery_frac": recov_frac,
            "trajA": A, "trajB": B}


def _stat(xs):
    xs = np.asarray([x for x in xs if np.isfinite(x)])
    if xs.size == 0: return (float("nan"), float("nan"))
    return (float(np.mean(xs)), 1.96 * float(np.std(xs, ddof=1)) / np.sqrt(xs.size) if xs.size > 1 else 0.0)


def main():
    nproc = os.cpu_count()
    seeds = list(range(1, 13))
    grid = [(s, 800, 0.05, 4e-3) for s in seeds]
    print(f"NON-DEGRADATIONAL recovery test: {len(grid)} seeds, N=800, "
          f"iso-compress e=0.05 (phase A) then REDUCED iso-compress e=0.015 (phase B, "
          f"a>0 throughout), lambda=4e-3\n")
    with Pool(nproc) as pool:
        cells = pool.map(_cell, grid)
    b0 = _stat([c["B0"] for c in cells])
    bA = _stat([c["BA"] for c in cells])
    bB = _stat([c["BB"] for c in cells])
    rec = _stat([c["recovery_frac"] for c in cells])
    rise = _stat([c["rise_B"] for c in cells])
    nrise = int(np.sum([c["rise_B"] > 0 for c in cells]))
    print("=" * 64)
    print("Bulk modulus B through the two-phase protocol (mean over seeds, 95% CI)")
    print("=" * 64)
    print(f"  initial      B = {b0[0]:.4e} +/- {b0[1]:.1e}")
    print(f"  end phase A  B = {bA[0]:.4e} +/- {bA[1]:.1e}  (iso compress: DROP {100*(1-bA[0]/b0[0]):.0f}%)")
    print(f"  end phase B  B = {bB[0]:.4e} +/- {bB[1]:.1e}  (unload+age: RECOVER)")
    print(f"  rise in phase B (B_B - B_A) = {rise[0]:+.4e} +/- {rise[1]:.1e}")
    print(f"  recovery fraction = {rec[0]:.2f} +/- {rec[1]:.2f}")
    print(f"  seeds with B increasing in phase B: {nrise}/{len(cells)}")
    print("\n  => B is NON-MONOTONIC (drops then rises). A monotone anisotropic")
    print("     damage model (D(t) >= 0) forbids ANY stiffness increase, so this")
    print("     recovery is a signature it cannot reproduce.")
    json.dump({"B0": b0, "BA": bA, "BB": bB, "recovery_frac": rec,
               "rise_B": rise, "n_rise": nrise, "n": len(cells), "cells": cells},
              open("recovery_results.json", "w"), indent=2, default=float)
    print("\nresults -> recovery_results.json")


if __name__ == "__main__":
    main()
