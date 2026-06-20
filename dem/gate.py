"""
gate.py
=======
WEEK-1 "gate" DRIVER.

Question being gated: does a directed-aging spring network REQUIRE a tensorial,
multi-timescale (relaxation-spectrum) constitutive closure, or does a simple
scalar single-timescale damage model suffice?

The driver ages several network seeds under fixed isotropic compression and
computes three diagnostics:

  (1) R_log = |Dlog B| / (|Dlog G| + eps)
        ratio of fractional change in bulk modulus to fractional change in shear
        modulus over the aging run, reported as mean +/- s.d. over seeds.
          R_log ~ 1  => B and G relax together  => scalar damage may suffice.
          R_log >> 1 => mode-selective (B relaxes much faster)  => TENSORIAL
                        closure needed (matches the shared-model prediction that
                        compression relaxes B faster, raising G/B -> auxetic nu).

  (2) TIME-DEPENDENCE of B(t): fit BOTH
          exponential:  B(t) = B_inf - dB * exp(-t/tau)
          logarithmic:  B(t) = a + b * log(t)
        and report which fits better (lower residual). Key check:
          exponential wins => a single-tau (Maxwell-like) closure is viable.
          logarithmic wins => single-tau FAILS; a broad relaxation SPECTRUM is
                              required.

  (3) CHANNEL FRACTION f_C via re-patterning. Aging changes the effective
        stiffness tensor C through two channels:
          (a) bond-stiffness changes (the "material"/stiffness channel), and
          (b) geometry/reference-configuration changes (node reference positions,
              bond rest lengths, connectivity).
        BLUEPRINT CONVENTION (matches Fig. 1 and the f_C >~ 0.6 decision rule):
            f_C = ||Delta C_stiffness|| / ||Delta C_total||   (STIFFNESS fraction)
        f_C near 1 => aging memory lives in bond stiffnesses (minimal C(t) theory
        valid); f_C near 0 => geometry carries the memory (need natural-config
        coupling). The minimal theory is claimed only for f_C >~ 0.6.

        We measure the geometry channel by re-patterning: take the AGED network,
        RESET its bond stiffnesses to the fresh value while KEEPING the aged
        reference geometry, remeasure C, and form
            f_geom = ||C_(aged-geom, fresh-k) - C_fresh|| / ||Delta C_total||,
        then report f_C := 1 - f_geom (stiffness fraction).

        *** DEGENERACY WARNING ***  In THIS scaffold the aging rule (aging.py)
        modifies only bond stiffnesses k; it never moves reference geometry
        (net.pos). Resetting k to fresh therefore recovers the fresh network
        exactly, so f_geom == 0 and f_C == 1 TRIVIALLY. The f_C diagnostic is
        VACUOUS here and is NOT a real test until a geometry-rearranging aging
        variant (rest-length plasticity / bond breaking-rewiring) is added.

Run
---
    python gate.py                 # default small production run
    python gate.py --smoke         # tiny ~200-bond quick test, fast
    python gate.py --nodes 400 --seeds 1 2 3 4 5

All randomness comes from explicit integer seeds.
"""

from __future__ import annotations

import argparse
import numpy as np

from network import generate_network
from mechanics import measure_moduli
from aging import age_network, training_F


# ----------------------------------------------------------------------------
# Fitting helpers
# ----------------------------------------------------------------------------
def fit_exponential(t, y):
    """Fit y = y_inf - dy*exp(-t/tau). Returns (params, sse, pred).

    Uses a small grid over tau (log-spaced) + linear least squares for the
    amplitude, avoiding a fragile nonlinear solver. Robust for short series."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    best = None
    taus = np.logspace(np.log10(max(t.min(), 1e-3) * 0.2),
                       np.log10(t.max() * 5.0), 60)
    for tau in taus:
        # y ~ c0 + c1 * (-exp(-t/tau));  linear in (c0, c1)
        X = np.column_stack([np.ones_like(t), -np.exp(-t / tau)])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ coef
        sse = float(np.sum((y - pred) ** 2))
        if best is None or sse < best[1]:
            best = ({"y_inf": coef[0], "dy": coef[1], "tau": tau}, sse, pred)
    return best


def fit_logarithmic(t, y):
    """Fit y = a + b*log(t). Returns (params, sse, pred)."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    X = np.column_stack([np.ones_like(t), np.log(t)])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    sse = float(np.sum((y - pred) ** 2))
    return ({"a": coef[0], "b": coef[1]}, sse, pred)


# ----------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------
def dlog(arr):
    """Fractional change |log(last/first)| of a positive series."""
    a0, a1 = arr[0], arr[-1]
    if a0 <= 0 or a1 <= 0:
        return abs(a1 - a0) / (abs(a0) + 1e-30)
    return abs(np.log(a1 / a0))


def C_vector(m):
    """Pack measured moduli into a 2-vector (B, G) used as a proxy for C.

    In the isotropic 2D model C is fully specified by (B, G); the Frobenius norm
    of Delta C reduces to the Euclidean norm of (Delta B, Delta G) up to fixed
    projector weights, which cancel in the ratio f_C."""
    return np.array([m["B"], m["G"]])


def run_one_seed(nodes, z_target, seed, mode, amp, t_max, n_steps, alpha,
                 n_samples, relax_tol, meas_strain, verbose=True):
    """Age one seed; return its time series + diagnostics + channel fraction."""
    def mf(n):
        m = measure_moduli(n, strain=meas_strain, tol=relax_tol)
        return {"B": m["B"], "G": m["G"], "nu": m["nu"]}

    # fresh network and its baseline moduli
    net = generate_network(n_nodes=nodes, z_target=z_target, seed=seed)
    m_fresh = mf(net)

    # keep a snapshot of the fresh state for the channel computation
    fresh_pos = net.pos.copy()
    fresh_k = net.k.copy()

    # age (modifies net.k in place; node reference positions net.pos are NOT
    # changed by aging here -- aging only relaxes internal DOF and updates k.
    # The "geometry" channel therefore refers to the trained stiffness pattern's
    # effect via the equilibrium configuration, which we probe by the k-reset.)
    series = age_network(net, mode=mode, amp=amp, t_max=t_max, n_steps=n_steps,
                         alpha=alpha, n_samples=n_samples, relax_tol=relax_tol,
                         measure_fn=mf)
    m_aged = {"B": series["B"][-1], "G": series["G"][-1], "nu": series["nu"][-1]}

    # ---- channel fraction ----
    # Total change in C (proxy = (B,G)):
    dC_total = C_vector(m_aged) - C_vector(m_fresh)
    # Geometry-frozen: keep aged geometry (net.pos unchanged here) but RESET k to
    # fresh uniform values, remeasure. Any residual change is the geometry/
    # configuration channel; the remainder is the material (bond-stiffness)
    # channel.
    net_reset = net.copy()
    net_reset.k = fresh_k.copy()      # reset stiffnesses to fresh
    m_geom = mf(net_reset)
    dC_geom = C_vector(m_geom) - C_vector(m_fresh)
    denom = np.linalg.norm(dC_total)
    # f_geom = geometry-channel fraction; f_C = stiffness fraction.
    # NOTE: f_geom is ~0 by construction here (aging never moves reference
    # geometry), so f_C ~ 1 is VACUOUS -- see the (3) docstring degeneracy warning.
    f_geom = float(np.linalg.norm(dC_geom) / denom) if denom > 0 else float("nan")
    f_C = 1.0 - f_geom if denom > 0 else float("nan")

    # ---- per-seed R_log and fits ----
    R_log = dlog(series["B"]) / (dlog(series["G"]) + 1e-9)

    diag = {
        "seed": seed,
        "z": net.z,
        "m_fresh": m_fresh,
        "m_aged": m_aged,
        "R_log": float(R_log),
        "f_C": f_C,
        "f_geom": f_geom,
        "series": series,
    }
    if verbose:
        print(f"  seed {seed}: z={net.z:.3f}  "
              f"B {m_fresh['B']:.3e}->{m_aged['B']:.3e}  "
              f"G {m_fresh['G']:.3e}->{m_aged['G']:.3e}  "
              f"nu {m_fresh['nu']:.3f}->{m_aged['nu']:.3f}  "
              f"R_log={R_log:.2f}  f_C={f_C:.3f}")
    return diag


def necessity_gate(nodes=400, z_target=4.5, seeds=(1, 2, 3),
                   mode="iso", amp=0.03, t_max=50.0, n_steps=120, alpha=0.08,
                   n_samples=16, relax_tol=1e-9, meas_strain=1e-4):
    """Full gate over several seeds. Prints a decision summary."""
    print("=" * 70)
    print("gate  (directed-aging 2D spring network)")
    print(f"nodes={nodes} z_target={z_target} mode={mode} amp={amp} "
          f"t_max={t_max} n_steps={n_steps} alpha={alpha} seeds={list(seeds)}")
    print("=" * 70)

    diags = []
    for s in seeds:
        diags.append(run_one_seed(nodes, z_target, s, mode, amp, t_max, n_steps,
                                  alpha, n_samples, relax_tol, meas_strain))

    # ---- (1) R_log over seeds ----
    R = np.array([d["R_log"] for d in diags])
    fC = np.array([d["f_C"] for d in diags])
    R_mean, R_sd = float(np.mean(R)), float(np.std(R))
    fC_mean, fC_sd = float(np.nanmean(fC)), float(np.nanstd(fC))

    # ---- (2) B(t) fit: pool the longest series (use seed with most samples) ----
    # average B(t) across seeds on the common (shortest) sample grid
    min_len = min(len(d["series"]["t"]) for d in diags)
    t_grid = diags[0]["series"]["t"][:min_len]
    B_stack = np.array([d["series"]["B"][:min_len] for d in diags])
    B_mean_t = B_stack.mean(axis=0)

    exp_par, exp_sse, _ = fit_exponential(t_grid, B_mean_t)
    log_par, log_sse, _ = fit_logarithmic(t_grid, B_mean_t)
    better = "exponential" if exp_sse < log_sse else "logarithmic"

    # ---- DECISION SUMMARY ----
    print()
    print("=" * 70)
    print("DECISION SUMMARY")
    print("=" * 70)
    print(f"(1) R_log = |Dlog B| / |Dlog G|  = {R_mean:.2f} +/- {R_sd:.2f}  "
          f"(per-seed: {np.round(R, 2).tolist()})")
    print(f"(2) B(t) time-dependence: exp SSE={exp_sse:.3e}  "
          f"log SSE={log_sse:.3e}  ->  '{better}' fits better")
    print(f"      exp params: y_inf={exp_par['y_inf']:.3e} dy={exp_par['dy']:.3e} "
          f"tau={exp_par['tau']:.3g}")
    print(f"      log params: a={log_par['a']:.3e} b={log_par['b']:.3e}")
    print(f"(3) channel fraction f_C = {fC_mean:.3f} +/- {fC_sd:.3f}  "
          f"(STIFFNESS fraction, >~0.6 => minimal theory valid)")
    if fC_mean > 0.999:
        print("    *** WARNING: f_C ~ 1 is VACUOUS in this scaffold -- aging never "
              "moves reference geometry, so the geometry channel is zero by\n"
              "        construction. NOT a real test until a geometry-rearranging "
              "aging variant is added (see (3) docstring).")
    print("-" * 70)

    # decision ladder
    print("DECISION LADDER:")
    if R_mean < 2.0:
        print(f"  R_log ~ 1 ({R_mean:.2f}): B and G co-relax -> SCALAR damage may "
              "suffice. STOP unless other diagnostics object.")
    else:
        print(f"  R_log >> 1 ({R_mean:.2f}): mode-selective relaxation -> TENSORIAL "
              "closure needed (B,G decouple; check nu-split).")
    nu_split = np.mean([d["m_aged"]["nu"] - d["m_fresh"]["nu"] for d in diags])
    print(f"  mean Delta nu (aged-fresh) = {nu_split:+.3f} "
          f"({'auxetic shift' if nu_split < 0 else 'non-auxetic'})")
    if better == "logarithmic":
        print("  B(t) is LOGARITHMIC -> single-tau closure FAILS; a relaxation "
              "SPECTRUM is required. (GO build spectrum.)")
    else:
        print("  B(t) is EXPONENTIAL -> single-tau (Maxwell) closure viable.")
    print("=" * 70)

    return {
        "R_mean": R_mean, "R_sd": R_sd,
        "fC_mean": fC_mean, "fC_sd": fC_sd,
        "exp_sse": exp_sse, "log_sse": log_sse, "better": better,
        "exp_par": exp_par, "log_par": log_par,
        "diags": diags,
    }


def main():
    p = argparse.ArgumentParser(description="gate driver")
    p.add_argument("--nodes", type=int, default=400)
    p.add_argument("--z", type=float, default=4.5)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--mode", choices=["iso", "uniaxial", "shear"], default="iso")
    p.add_argument("--amp", type=float, default=0.03)
    p.add_argument("--tmax", type=float, default=50.0)
    p.add_argument("--nsteps", type=int, default=120)
    p.add_argument("--alpha", type=float, default=0.08)
    p.add_argument("--nsamples", type=int, default=16)
    p.add_argument("--smoke", action="store_true",
                   help="tiny fast run (~200 bonds, 1 seed)")
    args = p.parse_args()

    if args.smoke:
        necessity_gate(nodes=110, z_target=4.6, seeds=(1,), mode="iso",
                       amp=0.03, t_max=20.0, n_steps=30, alpha=0.12,
                       n_samples=8, relax_tol=1e-8)
    else:
        necessity_gate(nodes=args.nodes, z_target=args.z, seeds=tuple(args.seeds),
                       mode=args.mode, amp=args.amp, t_max=args.tmax,
                       n_steps=args.nsteps, alpha=args.alpha,
                       n_samples=args.nsamples)


if __name__ == "__main__":
    main()
