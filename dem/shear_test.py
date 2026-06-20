"""
shear_test.py
=============
STAGE-2 SHEAR-ANISOTROPY BLIND TEST -- the tensor-vs-two-scalar decider.

Rationale
---------
Stage 1 gave R_log ~ 1.7: mode-selective and auxetic,
so AT LEAST a two-scalar (B,G) theory. A two-scalar isotropic model evolves only
B and G and stays ISOTROPIC -- it cannot encode a preferred direction. The full
fourth-order tensor theory is justified only if aging under a DIRECTIONAL load
imprints directional memory the isotropic (B,G) model cannot reproduce.

Test: age a fresh network under SIMPLE SHEAR (principal axes at +/-45 deg), then
measure the full 2D stiffness tensor of the unloaded network and read the
Poisson ratio along the two shear principal axes:
    split = nu_par(+45) - nu_perp(-45),   coupling = normal-shear C[0,2],C[1,2].
Both are identically zero for an isotropic material. A finite, amplitude-growing
split that the ISO-COMPRESSION control (the null) does NOT produce is the
falsifiable signature of a genuinely tensorial internal variable.

Controls / confounds
--------------------
- Finite disordered networks have an ANISOTROPY FLOOR (fresh split ~ +/-0.03-0.05
  at N=800) that shrinks with N. The decision compares shear vs iso CONTROL at
  matched aging dose and size; shear must exceed the iso null with separated CIs.
- Measured at small aging extent (pre-marginality), like the gate.
- Backend: fastmech (numba + sparse-Newton, validated <1e-5 vs L-BFGS).

Run:  python shear_test.py            # full test (parallel)
      python shear_test.py --quick
"""

from __future__ import annotations

import argparse
import json
import os
import numpy as np
from multiprocessing import Pool

from network import generate_network
from fastmech import relax_newton, measure_C_mandel, anisotropy_metrics, bond_energies_fast
from aging import training_F


def aging_anisotropy_trajectory(net, mode, amp, t_max=60.0, n_steps=240,
                                alpha=0.05, k_min=1e-3, n_samples=22, tol=1e-10):
    """Age under `mode`; at log-spaced samples measure the FULL stiffness tensor
    and its anisotropy metrics. Returns arrays incl. mean-modulus extent eM."""
    C0 = measure_C_mandel(net, tol=tol)
    a0 = anisotropy_metrics(C0)
    M0 = 0.5 * (a0["B"] + a0["G"])
    F = training_F(mode, amp)
    u, _ = relax_newton(net, F=F, tol=tol)
    dt = t_max / n_steps
    sample_steps = set(np.unique(
        np.round(np.logspace(0, np.log10(n_steps), n_samples)).astype(int)).tolist())

    keys = ("split", "coupling", "c02", "c12", "nu_par", "nu_perp", "B", "G")
    rec = {k: [] for k in keys}
    rec["eM"] = []
    for step in range(1, n_steps + 1):
        E = bond_energies_fast(net, u, F)
        Ebar = E.mean() if E.mean() > 0 else 1.0
        net.k = np.maximum(net.k - alpha * dt * (E / Ebar) * net.k, k_min)
        u, _ = relax_newton(net, F=F, u0=u, tol=tol)
        if step in sample_steps:
            C = measure_C_mandel(net, tol=tol)
            a = anisotropy_metrics(C)
            M = 0.5 * (a["B"] + a["G"])
            rec["eM"].append(abs(np.log(M0 / M)) if M > 0 else np.nan)
            for kk in keys:
                rec[kk].append(a[kk])
    rec = {k: np.asarray(v) for k, v in rec.items()}
    # fresh (paired) baselines for per-seed subtraction
    rec["split0"] = a0["split"]; rec["coupling0"] = a0["coupling"]
    rec["c02_0"] = a0["c02"]; rec["c12_0"] = a0["c12"]
    return rec


def metrics_at_extent(rec, target=0.12):
    """Anisotropy metrics at the first sample where mean-modulus extent >= target."""
    eM = rec["eM"]
    ok = np.isfinite(eM)
    idx = np.argmax((eM >= target) & ok) if np.any((eM >= target) & ok) else None
    if idx is None:                                   # never reached -> use last
        idx = int(np.where(ok)[0][-1]) if np.any(ok) else 0
    # PAIRED, per-seed aging-induced increments (subtract the fresh baseline so the
    # random fresh texture/disorder cancels; coherent shear signal survives).
    return {"dsplit": float(rec["split"][idx] - rec["split0"]),
            "dc02": float(rec["c02"][idx] - rec["c02_0"]),
            "dc12": float(rec["c12"][idx] - rec["c12_0"]),
            "split": float(rec["split"][idx]), "split0": float(rec["split0"]),
            "coupling": float(rec["coupling"][idx]),
            "nu_par": float(rec["nu_par"][idx]), "nu_perp": float(rec["nu_perp"][idx]),
            "eM": float(eM[idx])}


# ---- parallel worker ----
def _cell(arg):
    nN, sd, mode, amp, t_max, n_steps, alpha = arg
    net = generate_network(n_nodes=nN, z_target=4.5, seed=sd)
    rec = aging_anisotropy_trajectory(net, mode, amp, t_max=t_max,
                                      n_steps=n_steps, alpha=alpha)
    m = metrics_at_extent(rec, target=0.12)
    m.update({"N": nN, "seed": sd, "mode": mode, "amp": amp,
              "split0": float(rec["split0"]), "coupling0": float(rec["coupling0"])})
    return m


def _stat(xs):
    xs = np.asarray([x for x in xs if np.isfinite(x)])
    if xs.size == 0:
        return (float("nan"), float("nan"))
    m = float(np.mean(xs))
    sd = float(np.std(xs, ddof=1)) if xs.size > 1 else 0.0
    return (m, 1.96 * sd / np.sqrt(xs.size))


def paired_signflip_test(diffs, n_perm=20000):
    """Paired sign-flip permutation test. H0: paired differences symmetric about 0.
    Returns (observed mean, two-sided p-value). Deterministic RNG for reproducibility."""
    d = np.asarray([x for x in diffs if np.isfinite(x)])
    if d.size == 0:
        return (float("nan"), float("nan"))
    obs = abs(d.mean())
    rng = np.random.default_rng(12345)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, d.size))
    perm_means = np.abs((signs * d).mean(axis=1))
    p = float((np.sum(perm_means >= obs) + 1) / (n_perm + 1))
    return (float(d.mean()), p)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--procs", type=int, default=0)
    p.add_argument("--tmax", type=float, default=60.0)
    p.add_argument("--nsteps", type=int, default=200)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--out", type=str, default="shear_test_results.json")
    args = p.parse_args()

    if args.quick:
        sizes = [400]; seeds = [1, 2, 3, 4]
        conditions = [("shear", 0.05), ("iso", 0.05)]
    else:
        sizes = [1600]; seeds = list(range(1, 21))     # 20 seeds for submission-grade stats
        conditions = [("shear", 0.03), ("shear", 0.05), ("iso", 0.03)]

    nproc = args.procs or os.cpu_count()
    print(f"cores={nproc}  sizes={sizes}  seeds={seeds}  conditions={conditions}")
    print("Measuring |split|=|nu(+45)-nu(-45)| and normal-shear coupling at "
          "mean-modulus extent eM~0.12.\n")

    grid = [(nN, sd, mode, amp, args.tmax, args.nsteps, args.alpha)
            for nN in sizes for sd in seeds for (mode, amp) in conditions]
    with Pool(nproc) as pool:
        cells = pool.map(_cell, grid)

    print("=" * 84)
    print("RESULTS  -- PAIRED aging-induced increment, signed mean over seeds")
    print("  d_split = [nu(+45)-nu(-45)]_aged - _fresh   (coherent for shear, ~0 for iso/random)")
    print("=" * 84)
    table = {}
    for nN in sizes:
        for (mode, amp) in conditions:
            cs = [c for c in cells if c["N"] == nN and c["mode"] == mode and c["amp"] == amp]
            dsplit = _stat([c["dsplit"] for c in cs])         # SIGNED mean increment
            # shear-aligned coupling increment: pick the component with larger signal
            dc02 = _stat([c["dc02"] for c in cs]); dc12 = _stat([c["dc12"] for c in cs])
            dcoup = dc02 if abs(dc02[0]) >= abs(dc12[0]) else dc12
            table[(nN, mode, amp)] = {"dsplit": dsplit, "dcoup": dcoup}
            tag = f"{mode}@{amp}"
            excl0 = abs(dsplit[0]) > dsplit[1]                # CI excludes zero?
            print(f"  N={nN:5d} {tag:>10s}: d_split={dsplit[0]:+.4f}+/-{dsplit[1]:.4f} "
                  f"{'(!=0)' if excl0 else '(~0)':>6s}  d_coupling={dcoup[0]:+.4f}+/-{dcoup[1]:.4f}")

    # ---- decision ----
    print("\n" + "#" * 84 + "\nTENSOR vs TWO-SCALAR DECISION\n" + "#" * 84)
    verdicts = []
    for nN in sizes:
        iso_key = [(m, a) for (m, a) in conditions if m == "iso"]
        if not iso_key:
            continue
        iso_ds = table[(nN, iso_key[0][0], iso_key[0][1])]["dsplit"]
        iso_dc = table[(nN, iso_key[0][0], iso_key[0][1])]["dcoup"]
        amps = sorted(a for (m, a) in conditions if m == "shear")

        def sig(stat, isost):
            # signal if |mean| excludes 0 AND separated from the iso null's band
            return abs(stat[0]) > stat[1] and abs(stat[0]) - stat[1] > abs(isost[0]) + isost[1]

        print(f"\n  N={nN}: iso-control  d_split={iso_ds[0]:+.4f}+/-{iso_ds[1]:.4f}  "
              f"d_coupling={iso_dc[0]:+.4f}+/-{iso_dc[1]:.4f}  (null; should bracket 0)")
        sig_by_amp = []
        for a in amps:
            ds = table[(nN, "shear", a)]["dsplit"]; dc = table[(nN, "shear", a)]["dcoup"]
            s_split = sig(ds, iso_ds); s_coup = sig(dc, iso_dc)
            sig_by_amp.append((a, ds, dc, s_split or s_coup))
            flags = []
            if s_split: flags.append("split!=iso")
            if s_coup: flags.append("coupling!=iso")
            print(f"    shear@{a}: d_split={ds[0]:+.4f}+/-{ds[1]:.4f}  d_coupling={dc[0]:+.4f}+/-{dc[1]:.4f}  "
                  f"{'SIGNAL ['+'+'.join(flags)+']' if (s_split or s_coup) else 'no signal'}")
        # amplitude growth (use coupling, the lower-variance channel)
        grows = (len(sig_by_amp) >= 2 and
                 abs(sig_by_amp[-1][2][0]) > abs(sig_by_amp[0][2][0]) + max(sig_by_amp[0][2][1], 1e-9))
        any_signal = any(s for *_, s in sig_by_amp)
        biggest_signal = sig_by_amp[-1][3]
        if biggest_signal and grows:
            verdicts.append((nN, "TENSOR", "directional anisotropy exceeds iso null, excludes 0, grows with shear amplitude"))
        elif any_signal:
            verdicts.append((nN, "TENSOR (amplitude trend weak)", "directional anisotropy distinguishable from the iso null"))
        else:
            verdicts.append((nN, "TWO-SCALAR", "no directional anisotropy distinguishable from the iso null"))

    print()
    for nN, v, why in verdicts:
        print(f"  N={nN}: {v}  --  {why}")

    # paired sign-flip permutation test: shear@(max amp) vs iso control, by seed
    nN = max(sizes)
    amp_hi = max(a for (m, a) in conditions if m == "shear")
    shear_by_seed = {c["seed"]: c["dsplit"] for c in cells if c["N"] == nN and c["mode"] == "shear" and c["amp"] == amp_hi}
    iso_by_seed = {c["seed"]: c["dsplit"] for c in cells if c["N"] == nN and c["mode"] == "iso"}
    paired = [shear_by_seed[s] - iso_by_seed[s] for s in shear_by_seed if s in iso_by_seed]
    mean_d, pval = paired_signflip_test(paired)
    print(f"\n  Permutation test (N={nN}, shear@{amp_hi} vs iso control, {len(paired)} paired seeds):")
    print(f"    mean paired d_split = {mean_d:+.4f},  two-sided p = {pval:.4g}  "
          f"({'significant' if pval < 0.05 else 'NOT significant'} at 0.05)")
    # overall: require the largest N to support tensor
    big = [v for v in verdicts if v[0] == max(sizes)]
    overall = big[0][1] if big else "INCONCLUSIVE"
    print(f"\n  OVERALL (largest N): {overall}")
    print("#" * 76)

    with open(args.out, "w") as f:
        json.dump({"table": {f"N{n}_{m}_{a}": v for (n, m, a), v in table.items()},
                   "verdicts": verdicts, "permutation": {"mean": mean_d, "p": pval,
                   "n_paired": len(paired), "N": nN, "amp": amp_hi}, "cells": cells},
                  f, indent=2, default=float)
    print(f"\nresults -> {args.out}")


if __name__ == "__main__":
    main()
