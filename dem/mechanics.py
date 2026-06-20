"""
mechanics.py
============
Harmonic central-force spring mechanics on a periodic 2D network:

  - energy and gradient (analytic) for node displacements,
  - relaxation of internal DOF to mechanical equilibrium (L-BFGS or FIRE),
  - elastic moduli (bulk B, shear G) by applying small affine strains,
    relaxing internal DOF, and reading the energy curvature (energy method) or
    the resulting virial stress (stress method),
  - 2D Poisson ratio from B and G.

Energy
------
For bond i with current vector r_i (minimum-image, affine-mapped) and rest
length L0_i:
    E_i = (1/2) k_i (|r_i| - L0_i)^2,   E = sum_i E_i.

Affine strain protocol
----------------------
We deform the periodic box by F = I + eps (small symmetric eps) and map node
positions affinely as a starting guess, x -> F x, then RELAX the non-affine
(internal) displacements u at fixed F. The relaxed energy density as a function
of strain amplitude gives the modulus from the curvature:

    Volumetric (2D "bulk"):  eps = e * I        (e small)
        energy density  W(e) = (1/2) * B2D * (2e)^2 / 2 ... see below
    Pure shear:              eps = g * [[0,1],[1,0]]/... see below

We adopt the standard 2D linear-elastic relations. For an isotropic 2D solid
with area modulus (2D bulk) B and shear modulus G:
    W = (1/2) B (eps_xx + eps_yy)^2 / ??  -- to avoid sign/convention pitfalls we
MEASURE moduli by the *stress* method (virial stress vs imposed strain), which
is convention-robust, and ALSO provide the energy-curvature method as a cross
check. The reported B, G use the stress method.

2D virial (Cauchy) stress per unit area (box area A = L^2):
    sigma_ab = (1/A) sum_i k_i (|r_i| - L0_i) (r_i,a r_i,b) / |r_i|
For an imposed infinitesimal strain eps (symmetric), in the linear regime:
    sigma = C : eps.
Volumetric:  impose eps = e I  => sigma_xx = sigma_yy = 2 B e   (2D: dP = -B dV/V,
    here trace strain = 2e, pressure p = -(sigma_xx+sigma_yy)/2, B = -dp/d(ln A)).
Pure shear:  impose eps_xy = eps_yx = g (others 0) => sigma_xy = 2 G g.

We extract B and G by finite differences of the relaxed virial stress at +-strain.

2D Poisson ratio (plane, isotropic):
    nu = (B - G) / (B + G).
Auxetic when G > B (nu < 0).

NOTE ON VALIDATION: the stress-method moduli are validated against the
energy-curvature method inside measure_moduli (they should agree to a few
percent for a well-relaxed network). Near isostaticity relaxation is stiff;
if the two methods disagree strongly, treat the numbers as needing tuning
(tighter relaxation tolerance, larger network). This is surfaced in the return
dict as 'consistency'.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


# ----------------------------------------------------------------------------
# Energy and gradient
# ----------------------------------------------------------------------------
def _bond_vectors_affine(net, u, F):
    """Bond vectors for displacement field u under affine box map F.

    Node position model: x_node = F @ pos_node + u_node. Because the periodic
    image shift contributes a lattice vector that ALSO transforms affinely, the
    bond vector is:
        r_i = F @ (pos[b] + shift*L - pos[a]) + (u[b] - u[a])
    i.e. the affine part acts on the *reference* bond vector and the non-affine
    correction is the displacement difference.
    """
    a = net.bonds[:, 0]
    b = net.bonds[:, 1]
    ref = net.pos[b] + net.shifts * net.L - net.pos[a]          # (M,2)
    aff = ref @ F.T                                             # (M,2)
    du = u[b] - u[a]
    return aff + du


def energy(u_flat, net, F):
    u = u_flat.reshape(net.n_nodes, 2)
    r = _bond_vectors_affine(net, u, F)
    L = np.linalg.norm(r, axis=1)
    dL = L - net.L0
    return 0.5 * np.sum(net.k * dL * dL)


def gradient(u_flat, net, F):
    u = u_flat.reshape(net.n_nodes, 2)
    r = _bond_vectors_affine(net, u, F)
    L = np.linalg.norm(r, axis=1)
    L_safe = np.where(L > 1e-300, L, 1e-300)
    dL = L - net.L0
    # dE/dr_i = k dL * (r/|r|); force on b is +, on a is -
    coeff = (net.k * dL / L_safe)[:, None] * r                  # (M,2)
    g = np.zeros((net.n_nodes, 2))
    np.add.at(g, net.bonds[:, 1], coeff)
    np.add.at(g, net.bonds[:, 0], -coeff)
    return g.ravel()


def bond_energies(net, u=None, F=None):
    """Per-bond stored elastic energy (used by the aging rule)."""
    if u is None:
        u = np.zeros((net.n_nodes, 2))
    if F is None:
        F = np.eye(2)
    r = _bond_vectors_affine(net, u, F)
    L = np.linalg.norm(r, axis=1)
    dL = L - net.L0
    return 0.5 * net.k * dL * dL


# ----------------------------------------------------------------------------
# Relaxation
# ----------------------------------------------------------------------------
def relax(net, F=None, u0=None, tol=1e-10, maxiter=20000, method="L-BFGS-B"):
    """Relax internal displacements u at fixed affine box map F.

    Removes the global translation gauge afterwards (subtract mean displacement).
    Returns (u, info).
    """
    if F is None:
        F = np.eye(2)
    if u0 is None:
        u0 = np.zeros(net.n_nodes * 2)
    res = minimize(
        energy, u0.ravel(), args=(net, F), jac=gradient, method=method,
        options={"gtol": tol, "maxiter": maxiter, "ftol": 1e-16},
    )
    u = res.x.reshape(net.n_nodes, 2)
    u -= u.mean(axis=0)  # fix translation gauge
    info = {"success": bool(res.success), "nit": int(res.nit),
            "grad_norm": float(np.linalg.norm(res.jac))}
    return u, info


# ----------------------------------------------------------------------------
# Virial stress
# ----------------------------------------------------------------------------
def virial_stress(net, u, F):
    """2D Cauchy stress tensor (2x2) per unit (current) area.

    Uses reference box area A = L^2 * det(F). For small strain det(F) ~ 1, but
    we keep it exact."""
    r = _bond_vectors_affine(net, u, F)
    L = np.linalg.norm(r, axis=1)
    L_safe = np.where(L > 1e-300, L, 1e-300)
    dL = L - net.L0
    f = net.k * dL / L_safe                       # scalar tension/|r|
    # outer products r_a r_b summed with weight f
    sxx = np.sum(f * r[:, 0] * r[:, 0])
    syy = np.sum(f * r[:, 1] * r[:, 1])
    sxy = np.sum(f * r[:, 0] * r[:, 1])
    A = (net.L ** 2) * abs(np.linalg.det(F))
    return np.array([[sxx, sxy], [sxy, syy]]) / A


# ----------------------------------------------------------------------------
# Moduli
# ----------------------------------------------------------------------------
def measure_moduli(net, strain=1e-4, tol=1e-11):
    """Measure 2D bulk B, shear G, Poisson nu by affine strain + relaxation.

    Stress method (reported): central finite difference of relaxed virial stress.
    Energy method (cross check): curvature of relaxed energy density.

    Returns dict with B, G, nu, and consistency diagnostics.
    """
    A0 = net.L ** 2

    # reference relaxation (should be ~unstressed)
    u_ref, _ = relax(net, F=np.eye(2), tol=tol)

    # ---- Volumetric: F = (1+e) I ----
    def vol_F(e):
        return (1.0 + e) * np.eye(2)

    sig_p = _relaxed_stress(net, vol_F(+strain), u_ref, tol)
    sig_m = _relaxed_stress(net, vol_F(-strain), u_ref, tol)
    # trace strain = 2e; pressure p = -(sxx+syy)/2; B = dp/d(eps_vol),
    # eps_vol = 2e. d(-p) = (1/2) d(sxx+syy). B = (1/2) d(sxx+syy)/d(eps_vol).
    dtr = ((sig_p[0, 0] + sig_p[1, 1]) - (sig_m[0, 0] + sig_m[1, 1]))
    deps_vol = 2.0 * (2.0 * strain)
    B = 0.5 * dtr / deps_vol  # = (1/4) dtr/(2 strain)... see derivation in header
    # Equivalent compact form: B = (sxx+syy)_diff / (4 * eps_vol_perAxis)
    B = (sig_p[0, 0] + sig_p[1, 1] - sig_m[0, 0] - sig_m[1, 1]) / (4.0 * (2.0 * strain))

    # ---- Pure shear: F = I + g * offdiag ----
    def shear_F(g):
        Fm = np.eye(2)
        Fm[0, 1] = g
        Fm[1, 0] = g
        return Fm

    ss_p = _relaxed_stress(net, shear_F(+strain), u_ref, tol)
    ss_m = _relaxed_stress(net, shear_F(-strain), u_ref, tol)
    # sigma_xy = 2 G g  => G = d(sigma_xy) / (2 * 2g) for +-g central diff
    G = (ss_p[0, 1] - ss_m[0, 1]) / (2.0 * (2.0 * strain))

    # ---- Energy-curvature cross check ----
    def relaxed_energy(F):
        u, _ = relax(net, F=F, u0=u_ref, tol=tol)
        return energy(u.ravel(), net, F) / A0

    Wv_p = relaxed_energy(vol_F(+strain))
    Wv_m = relaxed_energy(vol_F(-strain))
    Wv_0 = relaxed_energy(np.eye(2))
    # W_vol = (1/2) B (eps_vol)^2 ; eps_vol = 2e ; d2W/de2 = 4 B (per axis e)
    d2W_de2 = (Wv_p - 2 * Wv_0 + Wv_m) / (strain ** 2)
    B_energy = d2W_de2 / 4.0

    Ws_p = relaxed_energy(shear_F(+strain))
    Ws_m = relaxed_energy(shear_F(-strain))
    Ws_0 = Wv_0
    # W_shear = (1/2)*(2G)*(2g)^2/2? careful: engineering shear gamma=2g.
    # Cleaner: dW/d(g) curvature; with F_xy=F_yx=g, eps_xy=g, energy density
    # W = 2 G g^2 (since W = G * eps_dev:eps_dev and eps_dev has two equal
    # off-diagonal g's contributing g^2+g^2=2g^2 -> but factor conventions vary).
    # We just report the stress-method G and use this as a same-sign sanity ratio.
    d2Ws = (Ws_p - 2 * Ws_0 + Ws_m) / (strain ** 2)
    G_energy = d2Ws / 4.0

    nu = (B - G) / (B + G) if (B + G) != 0 else float("nan")

    # consistency: relative gap between stress and energy estimates
    def relgap(x, y):
        d = abs(x) + abs(y)
        return abs(x - y) / d if d > 0 else 0.0

    consistency = {
        "B_stress": B, "B_energy": B_energy, "B_relgap": relgap(B, B_energy),
        "G_stress": G, "G_energy": G_energy, "G_relgap": relgap(G, G_energy),
    }

    return {
        "B": float(B), "G": float(G), "nu": float(nu),
        "ref_stress_norm": float(np.linalg.norm(virial_stress(net, u_ref, np.eye(2)))),
        "consistency": consistency,
    }


def _relaxed_stress(net, F, u0, tol):
    u, _ = relax(net, F=F, u0=u0, tol=tol)
    return virial_stress(net, u, F)


if __name__ == "__main__":
    from network import generate_network
    net = generate_network(n_nodes=200, z_target=4.6, seed=2)
    m = measure_moduli(net)
    print(f"z={net.z:.3f}  B={m['B']:.4e}  G={m['G']:.4e}  nu={m['nu']:.3f}")
    print("consistency:", {k: round(v, 4) for k, v in m["consistency"].items()})
