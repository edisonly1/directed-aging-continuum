"""
out_of_sample.py
================
Reviewer concern 4 (constitutive out-of-sample test). Calibrate the continuum
law on ISOTROPIC compression only, then PREDICT -- without refitting -- two
unseen protocols and compare the full modulus trajectories against the discrete
regularized model:
  (1) reduced-load:  age at e1, then drop to e2 < e1  (tests the recovery prediction);
  (2) mixed:         simultaneous compression + shear  (tests anisotropy B,G,split).

Discrete reference rule (per bond, same as calibrate.py):
   k_dot = -(1/tau0)[ k (dL/Lbar)^2 + lam (k - k_g) ].
Continuum law (modulus level, the implemented log-space target relaxation):
   b_dot = -r(eps) (b - b*),  b* = log(max(B_g - Ivol/(8 kappa_B), Bmin)/B_g),
   g_dot = -r(eps) (g - g*),  g* = log(max(G_g - Idev/(2 kappa_G), Gmin)/G_g),
   r(eps) = c (B_g Ivol + 2 G_g Idev)   (energy-proportional activity => eps^2 rate),
   Ivol = tr(eps)^2,  Idev = eps_dev:eps_dev.
"""
from __future__ import annotations
import json, os
import numpy as np
from multiprocessing import Pool
from scipy.optimize import least_squares
from network import generate_network
from fastmech import relax_newton, measure_fast, measure_C_mandel, anisotropy_metrics, _affine

# ----------------------------- discrete reference ---------------------------
def _bond_dL(net, u, F):
    r = _affine(net, F) + (u[net.bonds[:, 1]] - u[net.bonds[:, 0]])
    return np.linalg.norm(r, axis=1) - net.L0


def discrete_traj(net, F_of_t, lam, tau0=1.0, n_steps=300, k_min=1e-3, tol=1e-10,
                  full=False, n_samples=30):
    """Age under a (step-indexed) affine map F_of_t(step)->2x2. Sample B,G[,split]."""
    k_g = net.k.copy(); Lbar2 = float(np.mean(net.L0) ** 2)
    F = F_of_t(0); u, _ = relax_newton(net, F=F, tol=tol)
    dt = 1.0
    samp = set(np.unique(np.round(np.linspace(1, n_steps, n_samples)).astype(int)).tolist())
    out = {"step": [], "B": [], "G": [], "split": []}
    for step in range(1, n_steps + 1):
        F = F_of_t(step)
        u, _ = relax_newton(net, F=F, u0=u, tol=tol)
        dL = _bond_dL(net, u, F)
        drive = net.k * (dL * dL) / Lbar2
        net.k = np.maximum(net.k - (dt / tau0) * (drive + lam * (net.k - k_g)), k_min)
        if step in samp:
            if full:
                a = anisotropy_metrics(measure_C_mandel(net, tol=tol))
                B, G, sp = a["B"], a["G"], a["split"]
            else:
                m = measure_fast(net, tol=tol); B, G, sp = m["B"], m["G"], 0.0
            # guard against near-marginal relaxation failures (unphysical moduli)
            B = B if (1e-3 < B < 2.0) else np.nan
            G = G if (1e-3 < G < 2.0) else np.nan
            out["B"].append(B); out["G"].append(G); out["split"].append(sp)
            out["step"].append(step)
    return {k: np.asarray(v) for k, v in out.items()}


# ----------------------------- continuum law --------------------------------
def eps_of(mode, e, step, n_steps):
    """Return the small-strain tensor for a protocol at a given step."""
    if mode == "iso":
        return np.array([[-e, 0.0], [0.0, -e]])
    if mode == "reduced":                       # phase A then reduced phase B
        ee = e if step <= n_steps // 2 else 0.4 * e
        return np.array([[-ee, 0.0], [0.0, -ee]])
    if mode == "mixed":
        return np.array([[-e, e], [e, -e]]) * 0.0 + np.array([[-e, e], [e, -e]])


def continuum_traj(mode, e, steps, n_steps, Bg, Gg, kB, kG, c, Bmin=0.03, Gmin=0.03):
    b = 0.0; g = 0.0
    B = [Bg]; G = [Gg]
    rec = {"step": [], "B": [], "G": []}
    prev = 0
    for step in steps:
        # integrate the ODE from prev..step with the protocol strain
        for s in range(prev + 1, step + 1):
            eps = eps_of(mode, e, s, n_steps)
            Ivol = np.trace(eps) ** 2
            dev = eps - 0.5 * np.trace(eps) * np.eye(2)
            Idev = np.sum(dev * dev)
            Bstar = max(Bg - Ivol / (8 * kB), Bmin)
            Gstar = max(Gg - Idev / (2 * kG), Gmin)
            r = min(c * (Bg * Ivol + 2 * Gg * Idev), 5.0)   # clamp rate for stability
            # exact (unconditionally stable) relaxation over one unit step:
            bstar = np.log(Bstar / Bg); gstar = np.log(Gstar / Gg)
            b = bstar + (b - bstar) * np.exp(-r)
            g = gstar + (g - gstar) * np.exp(-r)
        rec["step"].append(step); rec["B"].append(Bg * np.exp(b)); rec["G"].append(Gg * np.exp(g))
        prev = step
    return {k: np.asarray(v) for k, v in rec.items()}


# ----------------------------- driver ---------------------------------------
def _disc_cell(arg):
    sd, mode, e, lam = arg
    net = generate_network(n_nodes=800, z_target=4.5, seed=sd)
    n_steps = 200
    if mode == "reduced":
        F_of = lambda s: (1.0 - (e if s <= n_steps // 2 else 0.4 * e)) * np.eye(2)
        full = False
    elif mode == "iso":
        F_of = lambda s: (1.0 - e) * np.eye(2)
        full = False
    elif mode == "mixed":
        def F_of(s):
            F = (1.0 - e) * np.eye(2); F[0, 1] = e; F[1, 0] = e; return F
        full = True
    tr = discrete_traj(net, F_of, lam, n_steps=n_steps, full=full)
    return tr


def avg_disc(seeds, mode, e, lam):
    with Pool(min(len(seeds), os.cpu_count())) as pool:
        cells = pool.map(_disc_cell, [(s, mode, e, lam) for s in seeds])
    keys = ("B", "G", "split")
    return {"step": cells[0]["step"],
            **{k: np.nanmean([c[k] for c in cells], axis=0) for k in keys},
            **{k + "_sd": np.nanstd([c[k] for c in cells], axis=0) for k in keys}}


def main():
    seeds = list(range(1, 7))
    lam = 0.0025                                   # discrete restoring strength
    Bg, Gg = 0.184, 0.0905

    # ---- CALIBRATE on iso e=0.035 only ----
    e_cal = 0.035
    iso = avg_disc(seeds, "iso", e_cal, lam)
    n_steps = 200

    def resid(p):
        kB, kG, c = np.exp(p)                       # positive params
        ct = continuum_traj("iso", e_cal, list(iso["step"]), n_steps, Bg, Gg, kB, kG, c)
        r = np.concatenate([(ct["B"] - iso["B"]) / Bg, (ct["G"] - iso["G"]) / Gg])
        return np.nan_to_num(r, nan=0.0)            # ignore failed-relaxation samples

    sol = least_squares(resid, np.log([0.02, 0.05, 2.0]),
                        bounds=(np.log([1e-3, 5e-3, 0.1]), np.log([0.3, 0.8, 80.0])))
    kB, kG, c = np.exp(sol.x)
    print(f"CALIBRATED on iso e=0.04:  kappa_B={kB:.4f}  kappa_G={kG:.4f}  c={c:.4f}")
    print(f"   iso fit relative RMSE: {np.sqrt(np.mean(resid(sol.x)**2)):.4f}")

    # ---- PREDICT (no refit) ----
    results = {"calib": {"kB": kB, "kG": kG, "c": c}}
    for mode, e in [("reduced", 0.04), ("mixed", 0.035)]:
        disc = avg_disc(seeds, mode, e, lam)
        cont = continuum_traj(mode, e, list(disc["step"]), n_steps, Bg, Gg, kB, kG, c)
        fin = np.isfinite(disc["B"]) & np.isfinite(disc["G"])
        errB = np.abs(cont["B"][fin] - disc["B"][fin]) / Bg
        errG = np.abs(cont["G"][fin] - disc["G"][fin]) / Gg
        results[mode] = {
            "step": list(map(int, disc["step"])),
            "disc_B": disc["B"].tolist(), "disc_G": disc["G"].tolist(),
            "cont_B": cont["B"].tolist(), "cont_G": cont["G"].tolist(),
            "disc_split": disc["split"].tolist(),
            "rmse_B": float(np.sqrt(np.mean(errB**2))),
            "rmse_G": float(np.sqrt(np.mean(errG**2))),
        }
        print(f"\nPREDICT [{mode}] e={e} (no refit):")
        print(f"   B trajectory relative RMSE: {results[mode]['rmse_B']:.4f}")
        print(f"   G trajectory relative RMSE: {results[mode]['rmse_G']:.4f}")
        if mode == "reduced":
            # recovery check: B dips then rises in phase B
            B = disc["B"]; half = len(B) // 2
            drop = B[:half].min(); end = B[-1]
            recov = (end - B[half - 1]) / (Bg - B[half - 1] + 1e-12)
            results[mode]["disc_recovery_frac"] = float(recov)
            Bc = cont["B"]
            recov_c = (Bc[-1] - Bc[half - 1]) / (Bg - Bc[half - 1] + 1e-12)
            results[mode]["cont_recovery_frac"] = float(recov_c)
            print(f"   reduced-load recovery: discrete {recov*100:.0f}%  vs continuum {recov_c*100:.0f}%")

    json.dump(results, open("out_of_sample_results.json", "w"), indent=2)
    print("\nresults -> out_of_sample_results.json")


if __name__ == "__main__":
    main()
