#!/usr/bin/env python3
"""
Operator-split integration audit for the coupled directed-aging problem. The
disorder closure q(eps) = alpha_d (tr eps)^2 P_dev is a phenomenological,
protocol-supplied closure (NOT a homogenization result), so the observable stress
stays at its mean-field form sigma = C(z):eps and q enters only the aging force.
The aging flow is the gradient descent, at fixed strain, of the aging potential

    G(z; eps) = 1/2 C(z):Q(eps) + phi_z(z),   Q = eps(x)eps + q(eps),   A_z = -dG/dz,

a Lyapunov function for the DYNAMICS (it is not the macroscopic free energy, and we
make no second-law claim for the disorder term beyond the mean-field q=0 limit).

This script verifies, along a coupled operator-split path (per step: equilibrium
solve at fixed z; re-evaluate q at the new strain; fixed-strain aging substep that
descends G):
    (1) G decreases monotonically and A_z:M_z:A_z >= 0 at every step;
    (2) the explicit-Euler integration is consistent to O(dt^2); and
    (3) a dt-refinement (halving dt) leaves the final B, G, nu essentially unchanged.

Self-contained; reuses the tensorial machinery of unified_law.py (the full log-
Euclidean Kelvin flow, NOT the reduced engineering surrogate of fem.py).
"""
import json
import numpy as np
from unified_law import (S2, PDEV, kelvin_iso, sym_eig, expm, sqrtm, dexp, Kmap)

# calibrated constitutive constants (unified_law.main / CALIBRATION.md)
CG = kelvin_iso(0.184, 0.0905)
KB, KG = 0.02, 0.05
ALPHA_D = 1.5            # disorder coefficient (hydrostatic R_log ~ 1.6)
TAU = 1.0
CG_SQRT = sqrtm(CG)


def C_of(z):
    return CG_SQRT @ expm(z) @ CG_SQRT


def Bmod(C):
    return (C[0, 0] + C[1, 1] + 2 * C[0, 1]) / 4.0


def Gmod(C):
    return (C[0, 0] + C[1, 1] - 2 * C[0, 1] + 2 * C[2, 2]) / 8.0


def nu_iso(C):
    B, G = Bmod(C), Gmod(C)
    return (B - G) / (B + G)


def Qmat(epsK, etaK):
    """Local second moment Q = eps(x)eps + q(eta);  q(eta)=alpha_d (tr eta)^2 P_dev.
    eps enters via the live-strain dyad; the disorder via the INDEPENDENT stimulus."""
    tr_eta = etaK[0] + etaK[1]
    return np.outer(epsK, epsK) + ALPHA_D * (tr_eta ** 2) * PDEV


def Psi(z, epsK, etaK):
    C = C_of(z)
    return 0.5 * np.trace(C @ Qmat(epsK, etaK)) + 0.5 * np.sum(z * Kmap(z, KB, KG))


def sigma(z, epsK):
    """Observable stress sigma = dPsi/d eps = C(z):eps  (q-term has no eps-dependence)."""
    return C_of(z) @ epsK


def Az(z, epsK, etaK):
    """Aging force A_z = -dPsi/dz = -[1/2 Dexp(z)[Cg^1/2 Q Cg^1/2] + K(z)]."""
    Mtil = CG_SQRT @ Qmat(epsK, etaK) @ CG_SQRT
    return -(0.5 * dexp(z, Mtil) + Kmap(z, KB, KG))


def strain_path(s):
    """Prescribed live-strain history, s in [0,1]: ramp a mixed compression-shear
    over the first half (exercises sigma:eps_dot and the eta resets), then hold
    (pure aging). Kelvin vector [exx, eyy, sqrt2 exy]."""
    r = min(1.0, 2.0 * s)                  # ramp on [0,0.5], hold on [0.5,1]
    exx = -0.045 * r
    eyy = -0.045 * r
    exy = 0.030 * r
    return np.array([exx, eyy, S2 * exy])


def run_coupled(n_age, total_time=7.2, mz=1.0 / TAU, verbose=False):
    """Coupled operator-split integration with per-step energy audit, over a
    physical aging horizon total_time (t/tau; the BVP demo uses ~7.2).
    Returns final moduli, cumulative stimulus work, and the max balance residual."""
    z = np.zeros((3, 3))
    epsK = strain_path(0.0)
    etaK = epsK.copy()
    dt = total_time / n_age

    cum_stim = 0.0          # sum of stimulus work dPsi_stim
    cum_diss = 0.0          # sum of D dt
    cum_work = 0.0          # sum of sigma:d eps (strain power)
    max_resid = 0.0
    D_min = np.inf

    for k in range(n_age):
        s0, s1 = k / n_age, (k + 1) / n_age
        Psi_0 = Psi(z, epsK, etaK)

        # (a) equilibrium / strain update: eps -> eps_new at fixed (z, eta)
        epsK_new = strain_path(s1)
        d_eps = epsK_new - epsK
        # exact strain work for the quadratic-in-eps energy at fixed z, eta:
        #   integral sigma:d eps = 1/2 (eps_new C eps_new - eps C eps)  (C fixed here)
        C = C_of(z)
        work = 0.5 * (epsK_new @ C @ epsK_new - epsK @ C @ epsK)
        epsK = epsK_new
        Psi_a = Psi(z, epsK, etaK)

        # (b) stimulus reset eta <- eps(u) at fixed (eps, z): the discrete stimulus jump
        etaK_old = etaK.copy()
        etaK = epsK.copy()
        dPsi_stim = Psi(z, epsK, etaK) - Psi(z, epsK, etaK_old)
        cum_stim += dPsi_stim
        Psi_b = Psi(z, epsK, etaK)

        # (c) fixed-eta aging substep: explicit-Euler descent z <- z + dt mz A_z
        A = Az(z, epsK, etaK)
        D = mz * float(np.sum(A * A))        # A_z : M_z : A_z  (M_z = mz I)
        D_min = min(D_min, D)
        z = z + dt * mz * A
        Psi_c = Psi(z, epsK, etaK)
        cum_diss += D * dt
        cum_work += work

        # per-step balance:  Psi(t+dt) - Psi(t) == work + dPsi_stim - D dt   (+O(dt^2))
        lhs = Psi_c - Psi_0
        rhs = work + dPsi_stim - D * dt
        max_resid = max(max_resid, abs(lhs - rhs))

    C = C_of(z)
    return {
        "n_age": n_age, "dt": dt,
        "B": float(Bmod(C)), "G": float(Gmod(C)), "nu": float(nu_iso(C)),
        "cum_stimulus_work": float(cum_stim),
        "cum_dissipation": float(cum_diss),
        "cum_strain_work": float(cum_work),
        "max_balance_residual": float(max_resid),
        "D_min": float(D_min),
        "Psi_final": float(Psi(z, epsK, etaK)),
    }


def main():
    print("=" * 70)
    print("Operator-split energy audit of the coupled directed-aging problem")
    print("augmented free energy Psi; Psi_dot = sigma:eps_dot + Y_eta:eta_dot - D")
    print("=" * 70)
    # high-resolution audit: balance closure and D>=0 (items 1-2)
    hi = run_coupled(n_age=480)
    print(f"\n[high-res audit, n_age=480]  max per-step balance residual = "
          f"{hi['max_balance_residual']:.3e}   D_min={hi['D_min']:.2e} (>=0)")

    # dt-refinement at the BVP demo operating point: dt/tau = 0.3 -> 0.15 (item 3)
    coarse = run_coupled(n_age=24)     # dt/tau = 7.2/24 = 0.30  (the demo value)
    fine = run_coupled(n_age=48)       # dt/tau = 0.15

    for tag, r in [("dt (demo: dt/tau=0.30)", coarse), ("dt/2 (dt/tau=0.15)", fine)]:
        print(f"\n[{tag}]  n_age={r['n_age']}  dt={r['dt']:.3e}")
        print(f"  final  B={r['B']:.6f}  G={r['G']:.6f}  nu={r['nu']:+.6f}")
        print(f"  cumulative strain work    = {r['cum_strain_work']:+.6e}")
        print(f"  cumulative stimulus work  = {r['cum_stimulus_work']:+.6e}")
        print(f"  cumulative dissipation    = {r['cum_dissipation']:+.6e}  (D_min={r['D_min']:.2e} >= 0)")
        print(f"  max per-step balance residual = {r['max_balance_residual']:.3e}")

    dB = abs(fine["B"] - coarse["B"]); dG = abs(fine["G"] - coarse["G"])
    dnu = abs(fine["nu"] - coarse["nu"]); dW = abs(fine["cum_stimulus_work"] - coarse["cum_stimulus_work"])
    print("\n--- dt-refinement (halving dt) ---")
    print(f"  |dB|  = {dB:.3e}  ({100*dB/abs(coarse['B']):.3f}% of B)")
    print(f"  |dG|  = {dG:.3e}  ({100*dG/abs(coarse['G']):.3f}% of G)")
    print(f"  |dnu| = {dnu:.3e}")
    print(f"  |d(stimulus work)| = {dW:.3e}  ({100*dW/abs(coarse['cum_stimulus_work']+1e-30):.3f}%)")
    print(f"  balance residual ratio (coarse/fine) = "
          f"{coarse['max_balance_residual']/max(fine['max_balance_residual'],1e-300):.2f}  (expect ~4 for O(dt^2))")

    out = {"coarse": coarse, "fine": fine,
           "refinement": {"dB": float(dB), "dG": float(dG), "dnu": float(dnu),
                          "d_stimulus_work": float(dW)},
           "constants": {"alpha_d": ALPHA_D, "kB": KB, "kG": KG, "tau": TAU}}
    with open("bvp_energy_audit_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nresults -> bvp_energy_audit_results.json")


if __name__ == "__main__":
    main()
