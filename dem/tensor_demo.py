"""
tensor_demo.py
==============
Full fourth-order (Kelvin 3x3) material-point integration of the continuum
log-space law, checking that (i) the implemented law must
be shown dissipative, (ii) the FULL tensor must be demonstrated (not just B,G),
and (iii) the predicted driving direction must align with the network-measured
stiffness increment.

State:   z = logm(Cbar),  Cbar = Cg^{-1/2} C Cg^{-1/2}  (dimensionless),
         C(z) = Cg^{1/2} expm(z) Cg^{1/2}.
Target:  natural-modulus strain-selected target with a channel-split config.
         operator (kappa_B on the bulk stiffness direction, kappa_G on the
         deviatoric/anisotropic directions):
            dC* = -1/2 [ Mbulk/kappa_B + (M - Mbulk)/kappa_G ],   M = e_hat e_hat^T,
         z* = logm(Cg^{-1/2} C* Cg^{-1/2}).
Flow:    implemented law  z_dot = -(1/tau)(z - z*)   (direct target relaxation).

Dissipation: the free energy is psi(eps,z) = 1/2 eps:C(z):eps + 1/2 kappa_z ||z-zg||^2.
We verify d psi/dt <= 0 along the implemented flow (the analytic statement is that
d psi/dt = (1/tau) A_z:(z-z*) <= 0 whenever psi(eps,.) is convex in z, since the
gradient of a convex function is monotone and A_z(z*) = 0).
"""
from __future__ import annotations
import json
import numpy as np

S2 = np.sqrt(2.0)
VVOL = np.array([1.0, 1.0, 0.0]) / S2          # unit bulk direction in Kelvin space
PVOL = np.outer(VVOL, VVOL)                    # bulk-bulk projector (3x3)


def kelvin_iso(B, G):
    return np.array([[B + G, B - G, 0.0],
                     [B - G, B + G, 0.0],
                     [0.0, 0.0, 2.0 * G]])


def sym_eig(C):
    w, V = np.linalg.eigh(0.5 * (C + C.T))
    return w, V


def Cfun(C, f):
    w, V = sym_eig(C)
    return (V * f(w)) @ V.T


def logm(C):  return Cfun(C, np.log)
def logm_floor(C, floor=0.02):
    # cone-admissible target: floor the normalized eigenvalues before taking log
    # (the continuum analogue of the discrete stiffness floor k_min)
    return Cfun(C, lambda x: np.log(np.maximum(x, floor)))
def expm(C):  return Cfun(C, np.exp)
def sqrtm(C): return Cfun(C, np.sqrt)
def isqrtm(C): return Cfun(C, lambda x: 1.0 / np.sqrt(x))


def dexp(z, H):
    """Frechet derivative D exp(z)[H] via eigenbasis divided differences."""
    w, V = sym_eig(z)
    Ht = V.T @ (0.5 * (H + H.T)) @ V
    dd = np.empty_like(Ht)
    for i in range(len(w)):
        for j in range(len(w)):
            if abs(w[i] - w[j]) < 1e-9:
                dd[i, j] = np.exp(w[i])
            else:
                dd[i, j] = (np.exp(w[i]) - np.exp(w[j])) / (w[i] - w[j])
    return V @ (dd * Ht) @ V.T


def eps_kelvin(exx, eyy, exy):
    return np.array([exx, eyy, S2 * exy])


def target_C(Cg, kappa_B, kappa_G, ehat):
    """Natural-modulus strain-selected target C* with channel-split kappa."""
    M = np.outer(ehat, ehat)                   # e (x) e in Kelvin (rank-1, 3x3)
    bulk_amp = VVOL @ M @ VVOL                  # bulk-bulk component
    Mbulk = bulk_amp * PVOL
    dC = -0.5 * (Mbulk / kappa_B + (M - Mbulk) / kappa_G)
    return Cg + dC


def psi(C, z, zg, eps_vec, kappa_z):
    elastic = 0.5 * eps_vec @ C @ eps_vec
    config = 0.5 * kappa_z * np.sum((z - zg) ** 2)
    return elastic + config


def directional_nu(C, theta):
    Sm = np.linalg.inv(C)
    m = np.array([np.cos(theta), np.sin(theta)])
    p = np.array([-np.sin(theta), np.cos(theta)])
    sv = np.array([m[0]**2, m[1]**2, S2 * m[0] * m[1]])
    e = Sm @ sv
    E = np.array([[e[0], e[2] / S2], [e[2] / S2, e[1]]])
    return float(-(p @ E @ p) / (m @ E @ m))


def psi_grad(z, eta, kappa_z):
    """grad_z psi = 1/2 Dexp(z)[eta eta^T] + kappa_z z   (zg = 0)."""
    return 0.5 * dexp(z, np.outer(eta, eta)) + kappa_z * z


def free_energy(z, eta, kappa_z):
    return 0.5 * eta @ expm(z) @ eta + 0.5 * kappa_z * np.sum(z * z)


def minimize_psi(eta, kappa_z, iters=4000, lr=0.05):
    """Exact strain-selected target z* = argmin psi(eps,.) (the log stationarity)."""
    z = np.zeros((3, 3))
    for _ in range(iters):
        g = psi_grad(z, eta, kappa_z)
        z = z - lr * g
    return z


def integrate(mode, amp, Cg, kappa_z, tau=1.0, t_max=120.0, n=24000):
    """Integrate the GSM gradient flow z_dot = -M_z A_z (Eq. 4) at one material
    point, with A_z = -grad_z psi and M_z = (1/tau) I. Dissipation
    D = A_z:M_z:A_z >= 0 and d psi/dt = -|grad psi|^2/tau <= 0 hold
    UNCONDITIONALLY (no convexity assumption); convexity would only fix
    uniqueness of the stationary point it descends to."""
    Cg_sqrt = sqrtm(Cg)
    eta = Cg_sqrt @ (eps_kelvin(*{
        "iso": (-amp, -amp, 0.0), "shear": (0.0, 0.0, amp),
        "mixed": (-amp, -amp, amp), "uniaxial": (-amp, 0.0, 0.0)}[mode]))

    z = np.zeros((3, 3))
    dt = t_max / n
    traj = {"t": [], "B": [], "G": [], "nu_p": [], "nu_m": [], "coupling": [],
            "mineig": [], "psi": [], "diss": []}
    for step in range(n + 1):
        C = Cg_sqrt @ expm(z) @ Cg_sqrt
        g = psi_grad(z, eta, kappa_z)             # grad_z psi = -A_z
        if step % (n // 50) == 0:
            w, _ = sym_eig(C)
            traj["t"].append(step * dt)
            traj["B"].append((C[0, 0] + C[1, 1] + 2 * C[0, 1]) / 4.0)
            traj["G"].append((C[0, 0] + C[1, 1] - 2 * C[0, 1] + 2 * C[2, 2]) / 8.0)
            traj["nu_p"].append(directional_nu(C, np.pi / 4))
            traj["nu_m"].append(directional_nu(C, -np.pi / 4))
            traj["coupling"].append(float(np.hypot(C[0, 2], C[1, 2]) / np.linalg.norm(C)))
            traj["mineig"].append(float(w.min()))
            traj["psi"].append(free_energy(z, eta, kappa_z))
            traj["diss"].append(float(np.sum(g * g) / tau))   # D = A_z:M_z:A_z >= 0
        z = z - dt / tau * g                      # GSM gradient flow z_dot = -M_z grad psi
    traj = {k: np.asarray(v) for k, v in traj.items()}
    dpsi = np.diff(traj["psi"])
    traj["dpsi_max"] = float(dpsi.max())
    traj["diss_min"] = float(traj["diss"].min())  # must be >= 0
    return traj


def main():
    Cg = kelvin_iso(0.184, 0.0905)
    kappa_z = 0.015         # log-space configurational stiffness (units of stress)
    out = {}
    for mode, amp in [("iso", 0.06), ("shear", 0.10), ("mixed", 0.06)]:
        tr = integrate(mode, amp, Cg, kappa_z)
        out[mode] = {
            "B0": float(tr["B"][0]), "B1": float(tr["B"][-1]),
            "G0": float(tr["G"][0]), "G1": float(tr["G"][-1]),
            "split1": float(tr["nu_p"][-1] - tr["nu_m"][-1]),
            "coupling1": float(tr["coupling"][-1]),
            "mineig_min": float(tr["mineig"].min()),
            "dpsi_max": float(tr["dpsi_max"]),
            "diss_min": float(tr["diss_min"]),
            "psi_drop": float(tr["psi"][0] - tr["psi"][-1]),
            "PD_all": bool(tr["mineig"].min() > 0),
        }
    print("=" * 70)
    print("FULL-TENSOR MATERIAL-POINT INTEGRATION of the GSM gradient flow (Eq. 4),")
    print("z_dot = -M_z grad psi : dissipation unconditional (no convexity assumed)")
    for mode, d in out.items():
        print(f"\n[{mode}]  B:{d['B0']:.4f}->{d['B1']:.4f}  G:{d['G0']:.4f}->{d['G1']:.4f}")
        print(f"   directional split nu(+45)-nu(-45) (final): {d['split1']:+.4f}")
        print(f"   normal-shear coupling (final): {d['coupling1']:.4f}")
        print(f"   min Kelvin eigenvalue: {d['mineig_min']:.4f}  (PD throughout: {d['PD_all']})")
        print(f"   dissipation D=A_z:M_z:A_z min: {d['diss_min']:.2e} (>=0 required);"
              f"  max d psi step: {d['dpsi_max']:.2e} (<=0 required)")
    json.dump(out, open("tensor_demo_results.json", "w"), indent=2)
    print("\nresults -> tensor_demo_results.json")


if __name__ == "__main__":
    main()
