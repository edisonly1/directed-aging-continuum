"""
aging.py
========
Directed-aging rule in the spirit of Pashine, Hexner, Liu & Nagel,
Science Advances 5, eaax4215 (2019).

Physical picture
----------------
The network is held under a FIXED imposed macroscopic strain (default: isotropic
compression). Bonds that store a lot of elastic energy are preferentially
softened (or stiffened) over time. The canonical Pashine "directed aging"
prescription softens highly stressed bonds, which reshapes the elastic response
toward the trained state and can drive the Poisson ratio auxetic.

We implement the energy-driven update:

    dk_i/dt = - a * alpha * (E_i / <E>)        (softening, default)
    or  + sign for stiffening,

where
  E_i      = stored elastic energy in bond i at the current (relaxed) state,
  <E>      = mean bond energy (normalization, keeps the rate scale-free),
  alpha    = aging rate constant,
  a        = aging-activity GATE in [0,1] (see SHARED MODEL CONTEXT): a -> 0
             freezes the kinetics (memory frozen in after unloading).

After each stiffness update the internal DOF are re-relaxed at the held strain
(the macroscopic F is fixed; only non-affine displacements move). Spring
constants are floored at k_min > 0 to keep the network rigid/positive-definite.

This maps onto the GSM closure of the shared model: stiffness C is a relaxing
internal variable; the per-bond energy E_i is the microscopic analogue of the
thermodynamic driving force toward the stationary target C*.

Training modes
--------------
  "iso"      : isotropic compression, F = (1 - e) I
  "uniaxial" : F = diag(1 - e, 1)         (compress x only)
  "shear"    : F = [[1, g],[g, 1]]
"""

from __future__ import annotations

import numpy as np

from mechanics import relax, bond_energies, energy


def training_F(mode, amp):
    """Affine box map for a given training mode and amplitude (>0 = compression)."""
    if mode == "iso":
        return (1.0 - amp) * np.eye(2)
    if mode == "uniaxial":
        F = np.eye(2)
        F[0, 0] = 1.0 - amp
        return F
    if mode == "shear":
        F = np.eye(2)
        F[0, 1] = amp
        F[1, 0] = amp
        return F
    raise ValueError(f"unknown training mode {mode!r}")


def age_step(net, F, u, dt, alpha=0.05, activity=1.0, direction="soften",
             k_min=1e-3, relax_tol=1e-11):
    """Advance the aging ODE by one explicit Euler step at fixed strain F.

    Parameters
    ----------
    net : SpringNetwork (modified IN PLACE: net.k updated)
    F   : (2,2) imposed affine map (held fixed)
    u   : current relaxed internal displacement (warm start)
    dt  : time step
    alpha : aging rate constant
    activity : aging-activity gate a in [0,1]; 0 => frozen (no update)
    direction : "soften" (default) or "stiffen"
    k_min : floor on spring constants

    Returns
    -------
    (u_new, dk_norm) : re-relaxed displacement and L2 norm of the stiffness change.
    """
    if activity <= 0.0:
        # frozen: no stiffness change, just ensure relaxed state
        u_new, _ = relax(net, F=F, u0=u, tol=relax_tol)
        return u_new, 0.0

    E = bond_energies(net, u=u, F=F)
    Ebar = E.mean() if E.mean() > 0 else 1.0
    sign = -1.0 if direction == "soften" else +1.0
    dk = sign * activity * alpha * dt * (E / Ebar) * net.k
    k_old = net.k.copy()
    net.k = np.maximum(net.k + dk, k_min)
    # re-relax internal DOF at the (unchanged) held strain
    u_new, _ = relax(net, F=F, u0=u, tol=relax_tol)
    return u_new, float(np.linalg.norm(net.k - k_old))


def age_network(net, mode="iso", amp=0.02, t_max=50.0, n_steps=200,
                alpha=0.05, activity=1.0, direction="soften",
                k_min=1e-3, sample_log=True, n_samples=20, relax_tol=1e-11,
                measure_fn=None):
    """Age a network under a fixed imposed strain, sampling observables in time.

    The network is held at F = training_F(mode, amp). Aging integrates with a
    fixed dt = t_max / n_steps. Observables are sampled at logarithmically (or
    linearly) spaced times via the optional measure_fn(net) -> dict.

    IMPORTANT: moduli are measured on the *unloaded* network (measure_fn should
    call mechanics.measure_moduli, which relaxes from the reference F=I), so the
    reported B(t), G(t) reflect the trained, frozen-in stiffness, not the held
    elastic stress.

    Returns
    -------
    dict with arrays: 't', and one array per measured observable key.
    """
    F = training_F(mode, amp)
    u, _ = relax(net, F=F, tol=relax_tol)
    dt = t_max / n_steps

    if sample_log:
        # log-spaced sample step indices in [1, n_steps]
        sample_steps = np.unique(
            np.round(np.logspace(0, np.log10(n_steps), n_samples)).astype(int)
        )
    else:
        sample_steps = np.unique(
            np.linspace(1, n_steps, n_samples).astype(int)
        )

    out = {"t": []}
    for step in range(1, n_steps + 1):
        u, _ = age_step(net, F, u, dt, alpha=alpha, activity=activity,
                        direction=direction, k_min=k_min, relax_tol=relax_tol)
        if step in sample_steps:
            t = step * dt
            out["t"].append(t)
            if measure_fn is not None:
                meas = measure_fn(net)
                for kk, vv in meas.items():
                    out.setdefault(kk, []).append(vv)
    out = {k: np.asarray(v) for k, v in out.items()}
    return out


if __name__ == "__main__":
    from network import generate_network
    from mechanics import measure_moduli
    net = generate_network(n_nodes=200, z_target=4.6, seed=3)
    m0 = measure_moduli(net)
    print(f"before: B={m0['B']:.3e} G={m0['G']:.3e} nu={m0['nu']:.3f}")

    def mf(n):
        m = measure_moduli(n, strain=1e-4, tol=1e-9)
        return {"B": m["B"], "G": m["G"], "nu": m["nu"]}

    res = age_network(net, mode="iso", amp=0.02, t_max=20, n_steps=40,
                      alpha=0.1, n_samples=8, relax_tol=1e-9, measure_fn=mf)
    print("t      :", np.round(res["t"], 2))
    print("B(t)   :", np.round(res["B"], 4))
    print("G(t)   :", np.round(res["G"], 4))
    print("nu(t)  :", np.round(res["nu"], 4))
