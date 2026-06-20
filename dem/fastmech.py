"""
fastmech.py
===========
Fast drop-in mechanics for the spring-network DEM:

  * numba-compiled (LLVM-native) energy / gradient / tangent-stiffness kernels,
  * sparse-Newton relaxation (Cholesky/LU solve of the tangent stiffness) instead
    of scipy L-BFGS -- converges in a few iterations for these near-harmonic
    systems, vs tens-to-hundreds for quasi-Newton near marginality,
  * a fast moduli measurement (measure_fast) matching mechanics.measure_moduli.

Correctness gate: validate_against_reference() checks B, G, nu against the
L-BFGS reference in mechanics.py. Worth running before you trust the speed.

Physics (tangent stiffness of a central-force bond)
---------------------------------------------------
Bond a-b, current vector r, length L, unit n=r/L, rest L0, stiffness k.
Axial force N = k (L - L0). The 2x2 tangent block is
    K = k * n n^T  +  (N / L) * (I - n n^T)
      = gc * I + (k - gc) * n n^T,   gc = N/L = k (L-L0)/L,
the second (geometric) term is the tension-stiffening that can soften the
transverse response under compression (N<0). The bond couples (a,b) DOF:
    H_aa += K, H_bb += K, H_ab -= K, H_ba -= K.
Global translation is a 2-fold null space; we pin node 0 to remove it and
restore the zero-mean gauge afterwards (matching mechanics.relax).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

try:
    from numba import njit
    _HAVE_NUMBA = True
except Exception:                                    # pragma: no cover
    _HAVE_NUMBA = False
    def njit(*a, **k):
        def deco(f):
            return f
        return deco if (a and callable(a[0]) is False) else (a[0] if a else deco)


# ---------------------------------------------------------------------------
# numba kernels (operate on flat arrays; affine part precomputed as `aff`)
# ---------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _energy_k(u, ba, bb, aff, k, L0):
    e = 0.0
    for i in range(ba.shape[0]):
        a = ba[i]; b = bb[i]
        dx = aff[i, 0] + u[b, 0] - u[a, 0]
        dy = aff[i, 1] + u[b, 1] - u[a, 1]
        L = np.sqrt(dx * dx + dy * dy)
        dL = L - L0[i]
        e += 0.5 * k[i] * dL * dL
    return e


@njit(cache=True, fastmath=True)
def _grad_k(u, ba, bb, aff, k, L0, g):
    g[:] = 0.0
    for i in range(ba.shape[0]):
        a = ba[i]; b = bb[i]
        dx = aff[i, 0] + u[b, 0] - u[a, 0]
        dy = aff[i, 1] + u[b, 1] - u[a, 1]
        L = np.sqrt(dx * dx + dy * dy)
        if L < 1e-300:
            continue
        f = k[i] * (L - L0[i]) / L
        gx = f * dx; gy = f * dy
        g[b, 0] += gx; g[b, 1] += gy
        g[a, 0] -= gx; g[a, 1] -= gy


@njit(cache=True, fastmath=True)
def _hess_triplets(u, ba, bb, aff, k, L0, rows, cols, vals):
    """Fill COO triplets for the 2N x 2N tangent stiffness. 16 entries/bond."""
    p = 0
    for i in range(ba.shape[0]):
        a = ba[i]; b = bb[i]
        dx = aff[i, 0] + u[b, 0] - u[a, 0]
        dy = aff[i, 1] + u[b, 1] - u[a, 1]
        L = np.sqrt(dx * dx + dy * dy)
        if L < 1e-300:
            L = 1e-300
        nx = dx / L; ny = dy / L
        ki = k[i]
        gc = ki * (L - L0[i]) / L            # geometric coefficient N/L
        km = ki - gc
        Kxx = gc + km * nx * nx
        Kyy = gc + km * ny * ny
        Kxy = km * nx * ny
        ax = 2 * a; ay = 2 * a + 1
        bx = 2 * b; by = 2 * b + 1
        # (a,a)+K, (b,b)+K, (a,b)-K, (b,a)-K  -- each 2x2
        for (r0, c0, s) in ((ax, ax, 1.0), (bx, bx, 1.0), (ax, bx, -1.0), (bx, ax, -1.0)):
            rows[p] = r0;     cols[p] = c0;     vals[p] = s * Kxx; p += 1
            rows[p] = r0;     cols[p] = c0 + 1; vals[p] = s * Kxy; p += 1
            rows[p] = r0 + 1; cols[p] = c0;     vals[p] = s * Kxy; p += 1
            rows[p] = r0 + 1; cols[p] = c0 + 1; vals[p] = s * Kyy; p += 1


# ---------------------------------------------------------------------------
# host-side wrappers
# ---------------------------------------------------------------------------
def _affine(net, F):
    a = net.bonds[:, 0]; b = net.bonds[:, 1]
    ref = net.pos[b] + net.shifts * net.L - net.pos[a]
    return ref @ F.T


def _prep(net):
    return (np.ascontiguousarray(net.bonds[:, 0]),
            np.ascontiguousarray(net.bonds[:, 1]),
            np.ascontiguousarray(net.k, dtype=float),
            np.ascontiguousarray(net.L0, dtype=float))


def relax_newton(net, F=None, u0=None, tol=1e-10, maxiter=60):
    """Sparse-Newton relaxation of internal DOF at fixed affine map F.

    Returns (u (N,2), info). Pins node 0 to kill translation; restores zero-mean.
    """
    if F is None:
        F = np.eye(2)
    N = net.n_nodes
    ba, bb, k, L0 = _prep(net)
    aff = np.ascontiguousarray(_affine(net, F))
    u = (np.zeros((N, 2)) if u0 is None else np.array(u0, dtype=float).reshape(N, 2)).copy()
    g = np.empty((N, 2))
    M = ba.shape[0]
    rows = np.empty(16 * M, dtype=np.int64)
    cols = np.empty(16 * M, dtype=np.int64)
    vals = np.empty(16 * M, dtype=float)

    # pinned DOF = node 0 (indices 0,1); keep the rest
    keep = np.arange(2 * N)
    keep = keep[(keep != 0) & (keep != 1)]

    nit = 0
    gnorm = np.inf
    for nit in range(1, maxiter + 1):
        _grad_k(u, ba, bb, aff, k, L0, g)
        gnorm = float(np.sqrt(np.sum(g * g)))
        if gnorm < tol:
            break
        _hess_triplets(u, ba, bb, aff, k, L0, rows, cols, vals)
        H = sp.coo_matrix((vals, (rows, cols)), shape=(2 * N, 2 * N)).tocsc()
        Hr = H[keep][:, keep]
        rhs = -g.ravel()[keep]
        lam = 0.0
        for _try in range(6):                       # Levenberg fallback if indefinite
            try:
                A = Hr if lam == 0.0 else (Hr + lam * sp.eye(Hr.shape[0], format="csc"))
                du_r = splu(A).solve(rhs)
                if np.all(np.isfinite(du_r)):
                    break
            except Exception:
                pass
            lam = 1e-8 if lam == 0.0 else lam * 10.0
        du = np.zeros(2 * N)
        du[keep] = du_r
        du = du.reshape(N, 2)
        # backtracking line search on energy
        E0 = _energy_k(u, ba, bb, aff, k, L0)
        alpha = 1.0
        for _ls in range(20):
            ut = u + alpha * du
            if _energy_k(ut, ba, bb, aff, k, L0) <= E0 + 1e-14 * abs(E0):
                break
            alpha *= 0.5
        u = u + alpha * du
    u -= u.mean(axis=0)
    return u, {"nit": nit, "grad_norm": gnorm, "success": gnorm < max(tol * 100, 1e-7)}


def _virial(net, u, F, aff=None):
    if aff is None:
        aff = _affine(net, F)
    r = aff + (u[net.bonds[:, 1]] - u[net.bonds[:, 0]])
    L = np.linalg.norm(r, axis=1)
    Ls = np.where(L > 1e-300, L, 1e-300)
    f = net.k * (L - net.L0) / Ls
    sxx = np.sum(f * r[:, 0] * r[:, 0])
    syy = np.sum(f * r[:, 1] * r[:, 1])
    sxy = np.sum(f * r[:, 0] * r[:, 1])
    A = (net.L ** 2) * abs(np.linalg.det(F))
    return np.array([[sxx, sxy], [sxy, syy]]) / A


def measure_fast(net, strain=1e-4, tol=1e-10):
    """Stress-method B, G, nu using sparse-Newton relaxation."""
    I = np.eye(2)
    u_ref, _ = relax_newton(net, F=I, tol=tol)

    def rstress(F):
        u, _ = relax_newton(net, F=F, u0=u_ref, tol=tol)
        return _virial(net, u, F)

    vp = rstress((1.0 + strain) * I)
    vm = rstress((1.0 - strain) * I)
    B = (vp[0, 0] + vp[1, 1] - vm[0, 0] - vm[1, 1]) / (4.0 * (2.0 * strain))
    Fp = np.eye(2); Fp[0, 1] = strain; Fp[1, 0] = strain
    Fm = np.eye(2); Fm[0, 1] = -strain; Fm[1, 0] = -strain
    G = (rstress(Fp)[0, 1] - rstress(Fm)[0, 1]) / (2.0 * (2.0 * strain))
    nu = (B - G) / (B + G) if (B + G) != 0 else float("nan")
    return {"B": float(B), "G": float(G), "nu": float(nu)}


def bond_energies_fast(net, u, F):
    aff = _affine(net, F)
    r = aff + (u[net.bonds[:, 1]] - u[net.bonds[:, 0]])
    L = np.linalg.norm(r, axis=1)
    dL = L - net.L0
    return 0.5 * net.k * dL * dL


# ---------------------------------------------------------------------------
# Full 2D stiffness tensor (Mandel/Kelvin 3x3) and directional Poisson ratio.
# Mandel basis for symmetric 2x2 tensors:  v(T) = [Txx, Tyy, sqrt(2) Txy].
# In this basis contractions and rotations are ordinary linear algebra, and the
# isotropic stiffness is block-diagonal (vol/dev) -- exactly the Kelvin form of
# Mehrabadi-Cowin (Kelvin form).
# ---------------------------------------------------------------------------
_S2 = np.sqrt(2.0)


def _mvec(T):
    return np.array([T[0, 0], T[1, 1], _S2 * T[0, 1]])


def measure_C_mandel(net, strain=1e-4, tol=1e-10):
    """Full 2D stiffness as a symmetric 3x3 Mandel matrix C (s = C e).

    Columns are the stress response to unit Mandel strains, via central
    differences of the relaxed virial stress. Symmetrized to remove numerical
    asymmetry."""
    I = np.eye(2)
    u_ref, _ = relax_newton(net, F=I, tol=tol)

    def dstress(dE):
        Sp = _virial(net, relax_newton(net, F=I + dE, u0=u_ref, tol=tol)[0], I + dE)
        Sm = _virial(net, relax_newton(net, F=I - dE, u0=u_ref, tol=tol)[0], I - dE)
        return (Sp - Sm) / (2.0 * strain)          # dStress / d(strain amplitude)

    s = strain
    col_xx = dstress(np.array([[s, 0.0], [0.0, 0.0]]))   # d sigma / d eps_xx
    col_yy = dstress(np.array([[0.0, 0.0], [0.0, s]]))   # d sigma / d eps_yy
    col_xy = dstress(np.array([[0.0, s], [s, 0.0]]))     # d sigma / d eps_xy (tensorial)

    C = np.empty((3, 3))
    C[:, 0] = _mvec(col_xx)
    C[:, 1] = _mvec(col_yy)
    C[:, 2] = _mvec(col_xy) / _S2          # unit Mandel shear strain = eps_xy = 1/sqrt2
    C = 0.5 * (C + C.T)
    return C


def directional_nu(C, theta):
    """Poisson ratio for uniaxial STRESS along direction theta (radians)."""
    S = np.linalg.inv(C)
    m = np.array([np.cos(theta), np.sin(theta)])
    p = np.array([-np.sin(theta), np.cos(theta)])
    s_vec = np.array([m[0] * m[0], m[1] * m[1], _S2 * m[0] * m[1]])   # mvec(m⊗m)
    e = S @ s_vec
    eps = np.array([[e[0], e[2] / _S2], [e[2] / _S2, e[1]]])
    eL = m @ eps @ m
    eT = p @ eps @ p
    return float(-eT / eL) if eL != 0 else float("nan")


def anisotropy_metrics(C):
    """Return (nu_par, nu_perp, split, coupling_norm, B, G).

    nu_par/nu_perp are along the simple-shear principal axes (+/-45 deg), where
    shear-induced anisotropy is maximal. coupling_norm = normal-shear coupling
    (C[0,2],C[1,2]) relative to ||C||; identically 0 for an isotropic material.
    B,G are the isotropic projections (sanity vs measure_fast)."""
    nu_par = directional_nu(C, np.pi / 4)
    nu_perp = directional_nu(C, -np.pi / 4)
    coupling = np.hypot(C[0, 2], C[1, 2]) / (np.linalg.norm(C) + 1e-30)
    # isotropic projection in Mandel basis: vol block (C[0,0]+C[1,1]+2C[0,1])/2 ~ 2B
    B = (C[0, 0] + C[1, 1] + 2.0 * C[0, 1]) / 4.0
    G = (C[0, 0] + C[1, 1] - 2.0 * C[0, 1] + 2.0 * C[2, 2]) / 8.0
    nrm = np.linalg.norm(C) + 1e-30
    return {"nu_par": nu_par, "nu_perp": nu_perp, "split": nu_par - nu_perp,
            "coupling": float(coupling),
            "c02": float(C[0, 2] / nrm), "c12": float(C[1, 2] / nrm),  # signed, normalized
            "B": float(B), "G": float(G)}


# ---------------------------------------------------------------------------
# correctness gate
# ---------------------------------------------------------------------------
def validate_against_reference(sizes=(150, 300), seeds=(1, 2), z=4.5):
    from network import generate_network
    from mechanics import measure_moduli
    print("VALIDATION: fastmech.measure_fast vs mechanics.measure_moduli (L-BFGS)")
    worst = 0.0
    for nN in sizes:
        for sd in seeds:
            net = generate_network(n_nodes=nN, z_target=z, seed=sd)
            ref = measure_moduli(net, strain=1e-4, tol=1e-11)
            fast = measure_fast(net, strain=1e-4, tol=1e-10)
            rB = abs(ref["B"] - fast["B"]) / (abs(ref["B"]) + 1e-30)
            rG = abs(ref["G"] - fast["G"]) / (abs(ref["G"]) + 1e-30)
            worst = max(worst, rB, rG)
            print(f"  N={nN:4d} seed={sd}: B ref={ref['B']:.5e} fast={fast['B']:.5e} (rel {rB:.2e}) | "
                  f"G ref={ref['G']:.5e} fast={fast['G']:.5e} (rel {rG:.2e}) | "
                  f"nu ref={ref['nu']:+.4f} fast={fast['nu']:+.4f}")
    ok = worst < 1e-3
    print(f"  worst relative modulus error = {worst:.2e}  =>  {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    import time
    print(f"numba available: {_HAVE_NUMBA}")
    t0 = time.time()
    ok = validate_against_reference()
    print(f"validation wall time {time.time()-t0:.1f}s (includes one-time numba compile)")
