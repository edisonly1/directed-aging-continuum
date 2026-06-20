"""
channel_test.py
===============
Stiffness-channel fraction f_C: how much of trained Delta-C the bond-stiffness
channel explains, versus the geometric (rest-length) channel. This is the number
that bounds the validity of the minimal C(t) theory (which lives at fixed
reference geometry) and answers the question "how much of real directed
aging does this channel explain?".

Two aging channels (after Pashine et al.'s k- and l-models):
  k-channel (stiffness): dk_i  = -(1-rho) alpha_k dt (E_i/<E>) k_i      (softening)
  l-channel (geometry):  dL0_i = +rho      alpha_l dt (l_i - L0_i)      (rest-length
                                                          creep toward current length)
rho in [0,1] mixes them: rho=0 is pure stiffness (the theory's channel),
rho=1 is pure geometry. Both are held under a fixed training strain.

Channel decomposition by RE-PATTERNING (Fig. 1 of the paper). With fresh (k0,L0_0)
and trained (k*,L0*):
  C_fresh = C(k0, L0_0),  C_aged = C(k*, L0*)
  C_stiff = C(k*, L0_0)   (aged stiffness on fresh geometry  -> stiffness channel)
  f_C = ||C_stiff - C_fresh||_F / ||C_aged - C_fresh||_F.
f_C ~ 1: stiffness channel dominates, minimal theory valid; f_C -> 0: geometry
carries the memory. The theory is the f_C -> 1 limit; f_C is a measured property
of the protocol, not a free parameter of the theory.

Backend: fastmech (validated). Run: python channel_test.py [--quick]
"""
from __future__ import annotations
import argparse, json, os
import numpy as np
from multiprocessing import Pool

from network import generate_network
from fastmech import relax_newton, measure_C_mandel, _affine


def _lengths(net, u, F):
    aff = _affine(net, F)
    r = aff + (u[net.bonds[:, 1]] - u[net.bonds[:, 0]])
    return np.sqrt((r * r).sum(axis=1))


def age_two_channel(net, rho, amp=0.03, alpha_k=0.06, alpha_l=0.06,
                    t_max=40.0, n_steps=160, k_min=1e-3, tol=1e-10):
    """Age both channels under iso compression; return (k*, L0*) and fresh (k0,L0_0)."""
    k0 = net.k.copy(); L00 = net.L0.copy()
    F = (1.0 - amp) * np.eye(2)
    u, _ = relax_newton(net, F=F, tol=tol)
    dt = t_max / n_steps
    for _ in range(n_steps):
        l = _lengths(net, u, F)
        E = 0.5 * net.k * (l - net.L0) ** 2
        Ebar = E.mean() if E.mean() > 0 else 1.0
        net.k = np.maximum(net.k - (1.0 - rho) * alpha_k * dt * (E / Ebar) * net.k, k_min)
        net.L0 = net.L0 + rho * alpha_l * dt * (l - net.L0)
        u, _ = relax_newton(net, F=F, u0=u, tol=tol)
    return net.k.copy(), net.L0.copy(), k0, L00


def f_C_from_repatterning(net0, kstar, L0star, k0, L00, tol=1e-10):
    """Build the four (k,L0) states and decompose Delta-C by Frobenius norm."""
    def C_of(k, L0):
        n = net0.copy(); n.k = k.copy(); n.L0 = L0.copy()
        return measure_C_mandel(n, tol=tol)
    C_fresh = C_of(k0, L00)
    C_aged = C_of(kstar, L0star)
    C_stiff = C_of(kstar, L00)        # aged stiffness, fresh geometry
    C_geom = C_of(k0, L0star)         # fresh stiffness, aged geometry
    dStiff = C_stiff - C_fresh; dGeom = C_geom - C_fresh; dTot = C_aged - C_fresh
    nS = np.linalg.norm(dStiff); nG = np.linalg.norm(dGeom); nT = np.linalg.norm(dTot)
    # bounded split (handles channel non-additivity): fraction of channel activity
    fC = nS / (nS + nG) if (nS + nG) > 0 else float("nan")
    # projection: fraction of the total change lying along the stiffness direction
    fproj = float(np.sum(dStiff * dTot) / np.sum(dTot * dTot)) if nT > 0 else float("nan")
    # non-additivity / interaction cross term, relative to total
    cross = float(np.linalg.norm(dTot - dStiff - dGeom) / nT) if nT > 0 else float("nan")
    return {"f_C": float(fC), "f_proj": fproj, "cross": cross, "dC_total": float(nT)}


def _nu2d(C):
    # 2D Poisson from Mandel C: B=(C00+C11+2C01)/4, G=(C00+C11-2C01+2C22)/8
    B = (C[0, 0] + C[1, 1] + 2 * C[0, 1]) / 4.0
    G = (C[0, 0] + C[1, 1] - 2 * C[0, 1] + 2 * C[2, 2]) / 8.0
    return (B - G) / (B + G)


def _cell(arg):
    rho, sd, nN, amp, ak, al, t_max, n_steps = arg
    net = generate_network(n_nodes=nN, z_target=4.5, seed=sd)
    net_ref = net.copy()
    kstar, L0star, k0, L00 = age_two_channel(net, rho, amp=amp, alpha_k=ak,
                                             alpha_l=al, t_max=t_max, n_steps=n_steps)
    res = f_C_from_repatterning(net_ref, kstar, L0star, k0, L00)
    # auxetic shift of the fully-aged state (physics readout)
    def C_of(k, L0):
        n = net_ref.copy(); n.k = k.copy(); n.L0 = L0.copy()
        return measure_C_mandel(n)
    res["dnu"] = float(_nu2d(C_of(kstar, L0star)) - _nu2d(C_of(k0, L00)))
    res["rho"] = rho; res["seed"] = sd
    return res


def _stat(xs):
    xs = np.asarray([x for x in xs if np.isfinite(x)])
    if xs.size == 0: return (float("nan"), float("nan"))
    return (float(np.mean(xs)), 1.96 * float(np.std(xs, ddof=1)) / np.sqrt(xs.size) if xs.size > 1 else 0.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--procs", type=int, default=0)
    p.add_argument("--nodes", type=int, default=600)
    p.add_argument("--out", type=str, default="channel_results.json")
    args = p.parse_args()
    rhos = [0.0, 0.25, 0.5, 0.75, 1.0]
    seeds = [1, 2, 3, 4] if args.quick else list(range(1, 11))
    nproc = args.procs or os.cpu_count()
    grid = [(r, s, args.nodes, 0.03, 0.06, 0.06, 40.0, 160) for r in rhos for s in seeds]
    print(f"f_C channel test: rho={rhos} seeds={seeds} nodes={args.nodes} on {nproc} cores\n")
    with Pool(nproc) as pool:
        cells = pool.map(_cell, grid)
    print("=" * 70)
    print("STIFFNESS-CHANNEL FRACTION f_C vs geometry mixing rho")
    print("  rho=0: pure stiffness (theory channel); rho=1: pure geometry")
    print("=" * 70)
    rows = {}
    for r in rhos:
        cs = [c for c in cells if c["rho"] == r]
        fc = _stat([c["f_C"] for c in cs]); fp = _stat([c["f_proj"] for c in cs])
        cx = _stat([c["cross"] for c in cs]); dn = _stat([c["dnu"] for c in cs])
        rows[r] = {"f_C": fc, "f_proj": fp, "cross": cx, "dnu": dn}
        print(f"  rho={r:.2f}: f_C={fc[0]:.3f}+/-{fc[1]:.3f}  (proj {fp[0]:+.2f}, "
              f"cross {cx[0]:.2f})   auxetic dnu={dn[0]:+.3f}+/-{dn[1]:.3f}")
    print("\n  => theory is the f_C->1 limit (rho=0). f_C is measurable and bounds validity;")
    print("     auxetic training weakens as the geometry channel grows (f_C falls).")
    print("     'cross' = nonlinear channel interaction (non-additivity), relative to total.")
    json.dump({"rows": {str(k): v for k, v in rows.items()}, "cells": cells},
              open(args.out, "w"), indent=2, default=float)
    print(f"\nresults -> {args.out}")


if __name__ == "__main__":
    main()
