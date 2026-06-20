"""
unified_law.py
==============
The continuum law integrated at a single material point. We evolve the full
fourth-order stiffness tensor in log-modulus coordinates (z = log of the
normalized C), so the stiffness can never leave the positive-definite cone, by a
gradient flow z_dot = -M_z grad psi. Two things this captures:

  (1) finite B/G selectivity under pure hydrostatic strain. At mean field only B
      would age, but the disorder shows up as the local-strain second moment
      <eta(x) eta> = eta_E (x) eta_E + alpha_d (tr E)^2 P_dev, whose deviatoric
      part ages G too -- that's the alpha_d term, which we fit, not derive.
  (2) a directional Poisson split nu_par != nu_perp under shear. This only appears
      once you use finite-strain (Green-Lagrange) kinematics: for simple shear
      E = 1/2 (F^T F - I) picks up a normal-shear coupling in E (x) E at O(gamma^3).
      It gives the right sign but is way smaller than the real network, so we treat
      it as a kinematic sanity check, not a quantitative result.

The configurational stiffness is K = kappa_B Pi_vol + kappa_G Pi_dev (projectors in
stiffness space, so it's rotationally covariant).

Free energy:  psi(eps,z) = 1/2 tr(exp(z) Mtil) + 1/2 z:K:z,  Mtil = Cg^{1/2} Meff Cg^{1/2}.
Dissipation:  D = A_z:M_z:A_z >= 0  (A_z = -grad psi, M_z > 0).
"""
from __future__ import annotations
import json
import numpy as np

S2 = np.sqrt(2.0)
VVOL = np.array([1.0, 1.0, 0.0]) / S2          # unit bulk direction (Kelvin strain space)
PVOL = np.outer(VVOL, VVOL)                    # volumetric projector (3x3)
PDEV = np.eye(3) - PVOL                         # deviatoric projector (3x3)


def kelvin_iso(B, G):
    return np.array([[B + G, B - G, 0.0], [B - G, B + G, 0.0], [0.0, 0.0, 2.0 * G]])


def sym_eig(C):
    w, V = np.linalg.eigh(0.5 * (C + C.T)); return w, V


def Cfun(C, f):
    w, V = sym_eig(C); return (V * f(w)) @ V.T


def expm(C): return Cfun(C, np.exp)
def sqrtm(C): return Cfun(C, np.sqrt)


def dexp(z, H):
    """Frechet derivative D exp(z)[H] via eigenbasis divided differences."""
    w, V = sym_eig(z); Ht = V.T @ (0.5 * (H + H.T)) @ V
    dd = np.empty_like(Ht)
    for i in range(3):
        for j in range(3):
            dd[i, j] = np.exp(w[i]) if abs(w[i]-w[j]) < 1e-9 else (np.exp(w[i])-np.exp(w[j]))/(w[i]-w[j])
    return V @ (dd * Ht) @ V.T


def green_lagrange_kelvin(F):
    E = 0.5 * (F.T @ F - np.eye(2))
    return np.array([E[0, 0], E[1, 1], S2 * E[0, 1]]), float(np.trace(E))


def Kmap(z, kB, kG):
    """K : Sym(3)->Sym(3),  K = kB Pi_vol + kG Pi_dev  (stiffness-space channels).
    Pi_vol(z) = (v^T z v) v v^T extracts the bulk component; Pi_dev = id - Pi_vol."""
    bulk = (VVOL @ z @ VVOL) * PVOL
    return kB * bulk + kG * (z - bulk)


def Meff(F, alpha_d):
    """Effective second moment of LOCAL strain: macroscopic dyad + disorder covariance."""
    etaE, trE = green_lagrange_kelvin(F)
    return np.outer(etaE, etaE) + alpha_d * (trE ** 2) * PDEV


def grad_psi(z, Cg_sqrt, Mtil, kB, kG):
    return 0.5 * dexp(z, Mtil) + Kmap(z, kB, kG)


def free_energy(z, Cg_sqrt, Mtil, kB, kG):
    return 0.5 * np.trace(expm(z) @ Mtil) + 0.5 * np.sum(z * Kmap(z, kB, kG))


def directional_nu(C, theta):
    Sm = np.linalg.inv(C); m = np.array([np.cos(theta), np.sin(theta)]); p = np.array([-np.sin(theta), np.cos(theta)])
    sv = np.array([m[0]**2, m[1]**2, S2*m[0]*m[1]]); e = Sm @ sv
    E = np.array([[e[0], e[2]/S2], [e[2]/S2, e[1]]]); return float(-(p@E@p)/(m@E@m))


def F_of(mode, amp):
    if mode == "iso":   return (1.0 - amp) * np.eye(2)
    if mode == "shear": F = np.eye(2); F[0, 1] = amp; F[1, 0] = amp; return F
    if mode == "mixed": F = (1.0 - amp) * np.eye(2); F[0, 1] = amp; F[1, 0] = amp; return F


def integrate(mode, amp, Cg, kB, kG, alpha_d, tau=1.0, t_max=200.0, n=40000):
    Cg_sqrt = sqrtm(Cg)
    Mtil = Cg_sqrt @ Meff(F_of(mode, amp), alpha_d) @ Cg_sqrt
    z = np.zeros((3, 3)); dt = t_max / n
    rec = {"B": [], "G": [], "split": [], "coupling": [], "mineig": [], "psi": [], "diss": []}
    for step in range(n + 1):
        C = Cg_sqrt @ expm(z) @ Cg_sqrt
        g = grad_psi(z, Cg_sqrt, Mtil, kB, kG)
        if step % (n // 50) == 0:
            w, _ = sym_eig(C)
            rec["B"].append((C[0,0]+C[1,1]+2*C[0,1])/4.0)
            rec["G"].append((C[0,0]+C[1,1]-2*C[0,1]+2*C[2,2])/8.0)
            rec["split"].append(directional_nu(C, np.pi/4) - directional_nu(C, -np.pi/4))
            rec["coupling"].append(float(np.hypot(C[0,2], C[1,2]) / np.linalg.norm(C)))
            rec["mineig"].append(float(w.min()))
            rec["psi"].append(free_energy(z, Cg_sqrt, Mtil, kB, kG))
            rec["diss"].append(float(np.sum(g*g)/tau))
        z = z - dt/tau * g
    rec = {k: np.asarray(v) for k, v in rec.items()}
    B0, G0 = rec["B"][0], rec["G"][0]
    Rlog = abs(np.log(rec["B"][-1]/B0)) / (abs(np.log(rec["G"][-1]/G0)) + 1e-12)
    return rec, Rlog


def main():
    Cg = kelvin_iso(0.184, 0.0905); kB, kG = 0.02, 0.05
    # calibrate alpha_d so the law's hydrostatic R_log ~ 1.6
    print("Calibrating disorder coefficient alpha_d to hydrostatic R_log...")
    best = None
    for ad in np.linspace(0.0, 1.5, 16):
        _, R = integrate("iso", 0.05, Cg, kB, kG, ad)
        if best is None or abs(R - 1.6) < abs(best[1] - 1.6):
            best = (ad, R)
    alpha_d = best[0]
    print(f"  alpha_d = {alpha_d:.3f} gives hydrostatic R_log = {best[1]:.2f}")

    out = {"alpha_d": float(alpha_d)}
    for mode, amp in [("iso", 0.05), ("shear", 0.08), ("mixed", 0.05)]:
        rec, R = integrate(mode, amp, Cg, kB, kG, alpha_d)
        out[mode] = {"B0": float(rec["B"][0]), "B1": float(rec["B"][-1]),
                     "G0": float(rec["G"][0]), "G1": float(rec["G"][-1]),
                     "Rlog": float(R), "split1": float(rec["split"][-1]),
                     "coupling1": float(rec["coupling"][-1]),
                     "mineig_min": float(rec["mineig"].min()),
                     "diss_min": float(rec["diss"].min()),
                     "dpsi_max": float(np.diff(rec["psi"]).max())}
        print(f"\n[{mode}] B {rec['B'][0]:.4f}->{rec['B'][-1]:.4f}  G {rec['G'][0]:.4f}->{rec['G'][-1]:.4f}"
              f"  R_log={R:.2f}")
        print(f"   split={out[mode]['split1']:+.4f}  coupling={out[mode]['coupling1']:.4f}"
              f"  PD(min eig)={out[mode]['mineig_min']:.3f}")
        print(f"   D_min={out[mode]['diss_min']:.2e} (>=0)  dpsi_max={out[mode]['dpsi_max']:.2e} (<=0)")

    # coupling vs shear amplitude (scaling check)
    print("\nCoupling vs shear amplitude (pure shear):")
    amps = [0.03, 0.05, 0.08, 0.12]; coups = []
    for a in amps:
        rec, _ = integrate("shear", a, Cg, kB, kG, alpha_d)
        coups.append(float(rec["coupling"][-1]))
        print(f"   gamma={a}: coupling={coups[-1]:.5f}  split={rec['split'][-1]:+.5f}")
    out["coupling_scaling"] = {"amps": amps, "coupling": coups}
    json.dump(out, open("unified_law_results.json", "w"), indent=2)
    print("\nresults -> unified_law_results.json")


if __name__ == "__main__":
    main()
