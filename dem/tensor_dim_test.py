"""
tensor_dim_test.py
==================
Does the trained anisotropy actually require the full fourth-order tensor, or
would a reduced (1-2 parameter) anisotropic descriptor suffice? We train the
same network under many uniaxial orientations, extract the ANISOTROPIC part of
the trained Kelvin stiffness for each, and measure the LINEAR dimensionality of
the set of trained-anisotropy directions by SVD. An effective dimension >1 shows
the stored anisotropy is not confined to a single FIXED direction in stiffness
space, so a damage descriptor of prescribed orientation cannot represent it.
NOTE: this does NOT by itself exclude a free-magnitude-AND-orientation model: a
nonlinear 2-parameter family can have a linear span >2. The necessity of going
beyond an isotropic two-scalar closure is established separately by the
directional Poisson split (shear_test.py); this measurement adds that the stored
direction is not fixed.

In 2D the symmetric Kelvin stiffness has 6 components; the isotropic subspace is
2-dimensional (B,G), leaving a 4-dimensional anisotropic complement.
"""
from __future__ import annotations
import json, os
import numpy as np
from multiprocessing import Pool
from network import generate_network
from fastmech import relax_newton, measure_C_mandel, _affine

S2 = np.sqrt(2.0)


def _iso_part(C):
    B = (C[0, 0] + C[1, 1] + 2 * C[0, 1]) / 4.0
    G = (C[0, 0] + C[1, 1] - 2 * C[0, 1] + 2 * C[2, 2]) / 8.0
    return np.array([[B + G, B - G, 0.0], [B - G, B + G, 0.0], [0.0, 0.0, 2 * G]])


def _aniso_vec(C):
    A = C - _iso_part(C)                       # anisotropic part (Mandel 3x3)
    return np.array([A[0, 0], A[1, 1], A[2, 2], S2 * A[0, 1], S2 * A[0, 2], S2 * A[1, 2]])


def _dL(net, u, F):
    aff = _affine(net, F)
    r = aff + (u[net.bonds[:, 1]] - u[net.bonds[:, 0]])
    return np.sqrt((r * r).sum(axis=1)) - net.L0


def _train(net, F, lam, n_steps, t_max, tol=1e-10):
    k_g = net.k.copy(); Lbar2 = float(np.mean(net.L0) ** 2); dt = t_max / n_steps
    u, _ = relax_newton(net, F=F, tol=tol)
    for _ in range(n_steps):
        dL = _dL(net, u, F)
        drive = net.k * (dL * dL) / Lbar2
        net.k = np.maximum(net.k - dt * (drive + lam * (net.k - k_g)), 1e-3)
        u, _ = relax_newton(net, F=F, u0=u, tol=tol)


def _cell(arg):
    sd, nN, e, lam, angles = arg
    base = generate_network(n_nodes=nN, z_target=4.5, seed=sd)
    A0 = _aniso_vec(measure_C_mandel(base))
    rows = []
    for th in angles:
        net = base.copy()
        m = np.array([np.cos(th), np.sin(th)])
        F = np.eye(2) - e * np.outer(m, m)     # uniaxial compression along angle th
        _train(net, F, lam, 160, 80.0)
        rows.append(_aniso_vec(measure_C_mandel(net)) - A0)   # aging-induced anisotropy
    M = np.array(rows)
    s = np.linalg.svd(M, compute_uv=False)
    return {"seed": sd, "svals": s.tolist()}


def main():
    angles = list(np.deg2rad([0, 30, 60, 90, 120, 150]))
    seeds = list(range(1, 9))
    grid = [(s, 800, 0.04, 4e-3, angles) for s in seeds]
    print(f"TENSOR DIMENSIONALITY test: {len(angles)} training orientations, "
          f"{len(seeds)} seeds, N=800\n")
    with Pool(os.cpu_count()) as pool:
        cells = pool.map(_cell, grid)
    S = np.array([c["svals"] for c in cells])      # (seeds, n_sv)
    Sn = S / S[:, :1]                               # normalize by largest per seed
    mean_sn = Sn.mean(0)
    # participation ratio = (sum s)^2 / sum s^2  -> effective dimensionality
    pr = np.array([(s.sum() ** 2) / (s ** 2).sum() for s in S])
    # count singular values above 10% of the largest (per seed), then average
    n_signif = np.array([(s >= 0.1 * s[0]).sum() for s in S])
    print("=" * 60)
    print("Singular-value spectrum of trained anisotropy (mean, normalized):")
    print("  " + "  ".join(f"{v:.3f}" for v in mean_sn))
    print(f"  participation ratio (effective dim) = {pr.mean():.2f} +/- "
          f"{1.96*pr.std(ddof=1)/np.sqrt(pr.size):.2f}")
    print(f"  singular values > 10% of leading = {n_signif.mean():.1f} +/- "
          f"{1.96*n_signif.std(ddof=1)/np.sqrt(n_signif.size):.1f}")
    print("\n  => effective dimension > 1 means the trained anisotropy is not")
    print("     confined to a single fixed direction, so a prescribed-orientation")
    print("     damage descriptor fails; this alone does not exclude a free")
    print("     magnitude+orientation model (see docstring).")
    json.dump({"mean_norm_svals": mean_sn.tolist(), "participation_ratio": float(pr.mean()),
               "pr_ci": float(1.96*pr.std(ddof=1)/np.sqrt(pr.size)),
               "n_signif": float(n_signif.mean()), "cells": cells},
              open("tensor_dim_results.json", "w"), indent=2, default=float)
    print("\nresults -> tensor_dim_results.json")


if __name__ == "__main__":
    main()
