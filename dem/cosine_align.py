"""
cosine_align.py
===============
Reviewer concern 3: test whether the network-measured aging-induced stiffness
increment Delta C aligns with the continuum-predicted driving direction -eps(x)eps.
Cosine alignment in the Kelvin inner product, across seeds, at small aging extent.
"""
from __future__ import annotations
import json, os
import numpy as np
from multiprocessing import Pool
from network import generate_network
from fastmech import relax_newton, measure_C_mandel, bond_energies_fast
from aging import training_F

S2 = np.sqrt(2.0)


def kelvin_drive(mode, amp):
    if mode == "iso":
        e = np.array([-amp, -amp, 0.0])
    elif mode == "shear":
        e = np.array([0.0, 0.0, S2 * amp])
    ehat = e
    return -np.outer(ehat, ehat)               # predicted driving -eps (x) eps (Kelvin 3x3)


def cos_kelvin(A, B):
    A = 0.5 * (A + A.T); B = 0.5 * (B + B.T)
    return float(np.sum(A * B) / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-30))


def aged_dC(net, mode, amp, extent=0.1, alpha=0.05, k_min=1e-3, tol=1e-10):
    """Age until mean-modulus log-extent reaches `extent`; return Delta C (Kelvin)."""
    C0 = measure_C_mandel(net, tol=tol)
    M0 = (C0[0, 0] + C0[1, 1] + 2 * C0[0, 1]) / 4.0 * 0.5 + \
         (C0[0, 0] + C0[1, 1] - 2 * C0[0, 1] + 2 * C0[2, 2]) / 8.0 * 0.5
    F = training_F(mode, amp)
    u, _ = relax_newton(net, F=F, tol=tol)
    dt = 60.0 / 240
    for _ in range(240):
        E = bond_energies_fast(net, u, F); Eb = E.mean() if E.mean() > 0 else 1.0
        net.k = np.maximum(net.k - alpha * dt * (E / Eb) * net.k, k_min)
        u, _ = relax_newton(net, F=F, u0=u, tol=tol)
        C = measure_C_mandel(net, tol=tol)
        M = (C[0, 0] + C[1, 1] + 2 * C[0, 1]) / 4.0 * 0.5 + \
            (C[0, 0] + C[1, 1] - 2 * C[0, 1] + 2 * C[2, 2]) / 8.0 * 0.5
        if M > 0 and abs(np.log(M0 / M)) >= extent:
            break
    return C - C0


def _cell(arg):
    sd, mode, amp = arg
    net = generate_network(n_nodes=800, z_target=4.5, seed=sd)
    dC = aged_dC(net, mode, amp)
    drive = kelvin_drive(mode, amp)
    # full alignment and anisotropic-part alignment (remove the isotropic B,G projection)
    return {"seed": sd, "mode": mode, "cos_full": cos_kelvin(dC, drive)}


def main():
    seeds = list(range(1, 13))
    grid = [(s, "iso", 0.05) for s in seeds] + [(s, "shear", 0.05) for s in seeds]
    with Pool(os.cpu_count()) as pool:
        cells = pool.map(_cell, grid)
    out = {}
    for mode in ("iso", "shear"):
        cs = np.array([c["cos_full"] for c in cells if c["mode"] == mode])
        out[mode] = {"cos_mean": float(cs.mean()),
                     "cos_ci": float(1.96 * cs.std(ddof=1) / np.sqrt(cs.size)),
                     "n": int(cs.size)}
        print(f"[{mode}] cos(Delta C, -eps(x)eps) = {cs.mean():+.3f} +/- {out[mode]['cos_ci']:.3f}  (n={cs.size})")
    json.dump(out, open("cosine_align_results.json", "w"), indent=2)
    print("results -> cosine_align_results.json")


if __name__ == "__main__":
    main()
