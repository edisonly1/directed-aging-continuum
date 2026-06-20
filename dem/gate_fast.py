"""
gate_fast.py
============
Parallel, numba+sparse-Newton-accelerated version of the production necessity
gate (see gate_production.py for the physics rationale: extent-resolved R_log,
finite-size study, marginality dilution, dt-robust decision metric).

Speed: ~16x per moduli measurement (sparse-Newton vs L-BFGS) x ~Ncores
(multiprocessing over the embarrassingly-parallel (size, seed) grid).

The numbers it computes are identical in definition to gate_production.py; the
mechanics backend (fastmech) is validated to <1e-5 against the L-BFGS reference.

Run:  python gate_fast.py                 # full study, all cores
      python gate_fast.py --quick
      python gate_fast.py --procs 8
"""

from __future__ import annotations

import argparse
import json
import os
import numpy as np
from multiprocessing import Pool

from network import generate_network
from fastmech import relax_newton, measure_fast, bond_energies_fast
from gate import fit_exponential, fit_logarithmic
from aging import training_F
from gate_production import r_log_at_extents     # identical estimator


# ---------------------------------------------------------------------------
# fast aging trajectory
# ---------------------------------------------------------------------------
def aging_trajectory_fast(net, mode="iso", amp=0.02, t_max=60.0, n_steps=240,
                          alpha=0.05, k_min=1e-3, n_samples=26, tol=1e-10,
                          meas_strain=1e-4):
    fresh = measure_fast(net, strain=meas_strain, tol=tol)
    F = training_F(mode, amp)
    u, _ = relax_newton(net, F=F, tol=tol)
    dt = t_max / n_steps
    sample_steps = set(np.unique(
        np.round(np.logspace(0, np.log10(n_steps), n_samples)).astype(int)).tolist())

    out = {"t": [], "B": [], "G": [], "nu": []}
    for step in range(1, n_steps + 1):
        E = bond_energies_fast(net, u, F)
        Ebar = E.mean() if E.mean() > 0 else 1.0
        net.k = np.maximum(net.k - alpha * dt * (E / Ebar) * net.k, k_min)
        u, _ = relax_newton(net, F=F, u0=u, tol=tol)
        if step in sample_steps:
            m = measure_fast(net, strain=meas_strain, tol=tol)
            out["t"].append(step * dt)
            out["B"].append(m["B"]); out["G"].append(m["G"]); out["nu"].append(m["nu"])
    traj = {k: np.asarray(v) for k, v in out.items()}
    traj["B0"] = fresh["B"]; traj["G0"] = fresh["G"]; traj["nu0"] = fresh["nu"]
    return traj


# ---------------------------------------------------------------------------
# worker: one (size, seed) cell  (top-level, picklable for spawn)
# ---------------------------------------------------------------------------
_EXTENTS = (0.1, 0.25, 0.5, 1.0)


def _run_cell(arg):
    nN, sd, z, mode, amp, t_max, n_steps, alpha = arg
    net = generate_network(n_nodes=nN, z_target=z, seed=sd)
    zval = net.z
    tr = aging_trajectory_fast(net, mode=mode, amp=amp, t_max=t_max,
                               n_steps=n_steps, alpha=alpha)
    res, R_end, _, _ = r_log_at_extents(tr, _EXTENTS)
    Rext = {e: (res[e][0] if res[e] is not None else float("nan")) for e in _EXTENTS}
    return {"N": nN, "seed": sd, "z": zval, "Rext": Rext, "R_end": R_end,
            "dnu": float(tr["nu"][-1] - tr["nu0"]),
            "t": tr["t"].tolist(), "B": tr["B"].tolist()}


def _stat(xs):
    xs = np.asarray([x for x in xs if np.isfinite(x)])
    if xs.size == 0:
        return (float("nan"), float("nan"), 0)
    m = float(np.mean(xs))
    sd = float(np.std(xs, ddof=1)) if xs.size > 1 else 0.0
    return (m, 1.96 * sd / np.sqrt(xs.size), int(xs.size))


def dt_convergence_fast(nodes=300, z=4.5, seed=1, mode="iso", amp=0.02,
                        t_max=60.0, alpha=0.05, n_steps_list=(120, 240, 480)):
    print("=" * 72)
    print("(0) dt-CONVERGENCE (sparse-Newton backend)")
    print("=" * 72)
    R10 = []
    relB = relG = None
    last = None
    for ns in n_steps_list:
        net = generate_network(n_nodes=nodes, z_target=z, seed=seed)
        tr = aging_trajectory_fast(net, mode=mode, amp=amp, t_max=t_max,
                                   n_steps=ns, alpha=alpha)
        res, R_end, _, _ = r_log_at_extents(tr, (0.1,))
        r10 = res[0.1][0] if res[0.1] is not None else float("nan")
        R10.append((ns, r10))
        if last is not None:
            relB = abs(tr["B"][-1] - last["B"][-1]) / (abs(tr["B"][-1]) + 1e-30)
            relG = abs(tr["G"][-1] - last["G"][-1]) / (abs(tr["G"][-1]) + 1e-30)
        last = tr
        print(f"  n_steps={ns:4d}: B_end={tr['B'][-1]:.4e} G_end={tr['G'][-1]:.4e} R@0.10={r10:.3f}")
    relR10 = abs(R10[-1][1] - R10[0][1]) / (abs(R10[-1][1]) + 1e-30)
    dec = relR10 < 0.05
    print(f"  decision metric R@0.10 rel change coarse->fine: {relR10:.1%} "
          f"({'CONVERGED' if dec else 'NOT converged'})")
    return {"decision_converged": bool(dec),
            "endpoint_converged": bool((relB or 0) < 0.05 and (relG or 0) < 0.05),
            "relR10": relR10, "R10_by_steps": R10}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--procs", type=int, default=0, help="0 = all cores")
    p.add_argument("--mode", choices=["iso", "uniaxial", "shear"], default="iso")
    p.add_argument("--amp", type=float, default=0.02)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--tmax", type=float, default=60.0)
    p.add_argument("--nsteps", type=int, default=240)
    p.add_argument("--out", type=str, default="gate_fast_results.json")
    args = p.parse_args()

    if args.quick:
        sizes = [150, 300]; seeds = [1, 2, 3]
    else:
        sizes = [800, 1250, 2000]; seeds = list(range(1, 17))

    nproc = args.procs or os.cpu_count()
    print(f"cores={nproc}  sizes={sizes}  seeds={seeds}  mode={args.mode} amp={args.amp}\n")

    dtc = dt_convergence_fast(nodes=300, mode=args.mode, amp=args.amp,
                              t_max=args.tmax, alpha=args.alpha)
    print()

    grid = [(nN, sd, 4.5, args.mode, args.amp, args.tmax, args.nsteps, args.alpha)
            for nN in sizes for sd in seeds]
    print(f"(A,B) FINITE-SIZE STUDY: {len(grid)} cells on {nproc} cores ...")
    with Pool(nproc) as pool:
        cells = pool.map(_run_cell, grid)

    # aggregate per size
    per_size = {}
    longest = None
    for nN in sizes:
        cs = [c for c in cells if c["N"] == nN]
        summ = {}
        for e in _EXTENTS:
            summ["R@%.2f" % e] = _stat([c["Rext"][e] for c in cs])
        summ["R@end"] = _stat([c["R_end"] for c in cs])
        summ["dnu"] = _stat([c["dnu"] for c in cs])
        per_size[nN] = {"z": float(np.mean([c["z"] for c in cs])), "summ": summ}
        line = f"  N={nN:5d} (z~{per_size[nN]['z']:.3f}): "
        for e in _EXTENTS:
            m, ci, _ = summ["R@%.2f" % e]
            line += f"R@{e:.2f}={m:.2f}+/-{ci:.2f} "
        me, cie, _ = summ["R@end"]; dn, dnci, _ = summ["dnu"]
        line += f"| R@end={me:.2f}+/-{cie:.2f} | dnu={dn:+.3f}+/-{dnci:.3f}"
        print(line)
        # keep the largest-size, first-seed trajectory for B(t) fit
        if nN == max(sizes):
            c0 = cs[0]; longest = (np.asarray(c0["t"]), np.asarray(c0["B"]))

    # (C) B(t) exp vs log
    t, B = longest
    ep, esse, _ = fit_exponential(t, B)
    lp, lsse, _ = fit_logarithmic(t, B)
    better = "exponential" if esse < lsse else "logarithmic"
    print(f"\n(C) B(t): exp SSE={esse:.3e}  log SSE={lsse:.3e} -> '{better}' "
          f"({np.log10(t.max()/max(t.min(),1e-9)):.1f} decades)")

    # decision
    print("\n" + "#" * 72 + "\nGO / NO-GO DECISION\n" + "#" * 72)
    R_by_N = [(N, per_size[N]["summ"]["R@0.10"][0]) for N in sorted(per_size)]
    print("  R@0.10 vs N: " + "  ".join(f"N{n}={r:.2f}" for n, r in R_by_N))
    Nmax = max(per_size)
    R_small = per_size[Nmax]["summ"]["R@0.10"][0]
    dnu = per_size[Nmax]["summ"]["dnu"][0]
    print(f"  largest N={Nmax}: R@0.10={R_small:.2f}  dnu={dnu:+.3f}  "
          f"| dt-decision-converged={dtc['decision_converged']}")
    verdict = []
    if not dtc["decision_converged"]:
        verdict.append("REFINE: decision metric not dt-converged.")
    if np.isfinite(R_small) and R_small >= 2.0 and dnu < -0.02:
        verdict.append("GO (tensorial candidate): R>=2 at small extent + auxetic. Proceed to shear blind test.")
    elif np.isfinite(R_small) and R_small >= 1.3 and dnu < -0.02:
        verdict.append("LEAN GO (>= two-scalar): mode-selective + auxetic; tensor needs nu_par != nu_perp shear test.")
    elif np.isfinite(R_small) and R_small < 1.2:
        verdict.append("LEAN STOP (scalar): B,G co-relax even at small extent.")
    else:
        verdict.append("INCONCLUSIVE.")
    # trend
    rs = [r for _, r in R_by_N if np.isfinite(r)]
    if len(rs) >= 3:
        trend = "rising" if rs[-1] > rs[0] + 0.2 else ("falling" if rs[-1] < rs[0] - 0.2 else "plateau")
        verdict.append(f"R@0.10(N) trend: {trend} ({rs[0]:.2f}->{rs[-1]:.2f}) "
                       f"-- {'fluctuations intrinsic (finite R)' if trend!='rising' else 'approaching mean-field R->inf'}.")
    for v in verdict:
        print("  * " + v)
    print("#" * 72)

    out = {"dt": dtc, "per_size": {str(k): v["summ"] for k, v in per_size.items()},
           "z_by_size": {str(k): per_size[k]["z"] for k in per_size},
           "Bt": {"exp_sse": esse, "log_sse": lsse, "better": better},
           "verdict": verdict, "cells": cells}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nresults -> {args.out}")


if __name__ == "__main__":
    main()
