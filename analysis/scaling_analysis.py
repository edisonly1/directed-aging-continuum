#!/usr/bin/env python3
"""
scaling_analysis.py
===================
Test the theory-thread prediction that the trained Poisson-ratio change

    Delta_nu = nu_trained - nu_initial   is proportional to eps_train^2

against digitized directed-aging data (Pashine et al., Sci. Adv. 5, eaax4215 (2019),
Fig. 1B/1D; or Hexner et al., PRR 2, 043231 (2020), Fig. 2b/Fig. 3).

It fits Delta_nu vs |training strain| to two single-parameter models
    quadratic:  Delta_nu = a * eps^2
    linear:     Delta_nu = b * eps
and reports R^2 and AIC for each, plus a general power-law exponent fit
    Delta_nu = c * eps^p   (p is the headline number: ~2 supports the prediction).

Dependency-light: standard library only (math). NumPy used only if available
(for the power-law fit); falls back gracefully if not installed.

HOW TO USE
----------
1. Open the named figure in a digitizer (WebPlotDigitizer, https://apps.automeris.io).
2. At ONE fixed aging time, read nu off each different-training-strain curve.
3. Replace the PLACEHOLDER arrays below with your real (eps, nu) points.
4. Run:  python3 scaling_analysis.py
"""

import math

# ======================================================================
# ============================ PLACEHOLDER =============================
# ======================================================================
# !!! FAKE NUMBERS -- DO NOT INTERPRET. REPLACE WITH DIGITIZED VALUES. !!!
# Source the user must digitize:
#   Sci. Adv. (eaax4215 / arXiv:1903.05776) Fig. 1B  -- nu vs aging time,
#       one curve per aging strain. Read nu at a single common fixed time.
#   or PRR (arXiv:1909.00481) Fig. 2b -- linear-response nu vs time per eps_Age.
#
# eps_train : magnitude |T| of the training/aging strain (positive numbers).
# nu_meas   : measured Poisson ratio at the chosen fixed aging time.
# nu_initial: the unaged Poisson ratio (Sci. Adv. quotes nu_initial = 0.38).
#
# The values below were generated from a known a*eps^2 law plus a little noise
# ONLY so the script runs out of the box. They are NOT real data.
NU_INITIAL = 0.38  # unaged Poisson ratio; Sci. Adv. horizontal line = 0.38

eps_train = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15]      # |T|, PLACEHOLDER
nu_meas   = [0.378, 0.372, 0.362, 0.347, 0.330, 0.305, 0.262]  # PLACEHOLDER
# ======================================================================
# ========================== END PLACEHOLDER ===========================
# ======================================================================


def delta_nu(nu_list, nu0):
    """Trained change; sign flipped so auxetic drop -> positive Delta for fitting."""
    # We fit |Delta_nu| against eps so both models are positive-amplitude.
    return [abs(nu - nu0) for nu in nu_list]


def fit_one_param(xs, ys, basis):
    """Least-squares fit y = k * basis(x) (single parameter through origin).
    Returns (k, r_squared, sse, n)."""
    fx = [basis(x) for x in xs]
    num = sum(f * y for f, y in zip(fx, ys))
    den = sum(f * f for f in fx)
    k = num / den if den != 0 else float("nan")
    preds = [k * f for f in fx]
    sse = sum((y - p) ** 2 for y, p in zip(ys, preds))
    ybar = sum(ys) / len(ys)
    sst = sum((y - ybar) ** 2 for y in ys)
    r2 = 1.0 - sse / sst if sst != 0 else float("nan")
    return k, r2, sse, len(ys)


def aic(sse, n, num_params):
    """Gaussian-error AIC. Lower is better. +1 param for the implicit variance."""
    if sse <= 0:
        sse = 1e-300
    return n * math.log(sse / n) + 2 * (num_params + 1)


def fit_powerlaw(xs, ys):
    """Fit y = c * x^p by linear regression in log-log space.
    Returns (c, p, r2_loglog) or None if not enough valid points."""
    lx, ly = [], []
    for x, y in zip(xs, ys):
        if x > 0 and y > 0:
            lx.append(math.log(x))
            ly.append(math.log(y))
    n = len(lx)
    if n < 2:
        return None
    mx = sum(lx) / n
    my = sum(ly) / n
    sxx = sum((x - mx) ** 2 for x in lx)
    sxy = sum((x - mx) * (y - my) for x, y in zip(lx, ly))
    if sxx == 0:
        return None
    p = sxy / sxx
    b = my - p * mx
    c = math.exp(b)
    preds = [b + p * x for x in lx]
    sse = sum((y - q) ** 2 for y, q in zip(ly, preds))
    sst = sum((y - my) ** 2 for y in ly)
    r2 = 1.0 - sse / sst if sst != 0 else float("nan")
    return c, p, r2


def main():
    if len(eps_train) != len(nu_meas):
        raise SystemExit("eps_train and nu_meas must have the same length.")
    if len(eps_train) < 3:
        print("WARNING: fewer than 3 points; fits are not meaningful.\n")

    dnu = delta_nu(nu_meas, NU_INITIAL)

    print("=" * 64)
    print(" Delta_nu vs training strain : quadratic vs linear scaling test")
    print("=" * 64)
    print(" (Reminder: data below is PLACEHOLDER unless you replaced it.)\n")
    print(f" nu_initial = {NU_INITIAL}")
    print(f" {'eps':>8} {'nu':>8} {'|Delta_nu|':>12}")
    for e, nu, d in zip(eps_train, nu_meas, dnu):
        print(f" {e:8.4f} {nu:8.4f} {d:12.5f}")
    print()

    a, r2_q, sse_q, n = fit_one_param(eps_train, dnu, lambda x: x * x)
    b, r2_l, sse_l, _ = fit_one_param(eps_train, dnu, lambda x: x)

    aic_q = aic(sse_q, n, 1)
    aic_l = aic(sse_l, n, 1)

    print(" Model: |Delta_nu| = a * eps^2   (PREDICTION)")
    print(f"   a    = {a:.5g}")
    print(f"   R^2  = {r2_q:.5f}")
    print(f"   AIC  = {aic_q:.3f}\n")

    print(" Model: |Delta_nu| = b * eps     (linear alternative)")
    print(f"   b    = {b:.5g}")
    print(f"   R^2  = {r2_l:.5f}")
    print(f"   AIC  = {aic_l:.3f}\n")

    better = "quadratic (eps^2)" if aic_q < aic_l else "linear (eps)"
    dAIC = abs(aic_q - aic_l)
    print(f" --> Lower AIC (better fit): {better}   (Delta_AIC = {dAIC:.3f})")
    print("     Delta_AIC < 2: models indistinguishable from this data.\n")

    pl = fit_powerlaw(eps_train, dnu)
    if pl:
        c, p, r2_ll = pl
        print(" Free power-law fit: |Delta_nu| = c * eps^p")
        print(f"   c = {c:.5g}   p = {p:.3f}   (log-log R^2 = {r2_ll:.4f})")
        print("   p ~ 2 supports the quadratic prediction; p ~ 1 supports linear.")
        print("   NOTE: at FIXED aging time, saturation + the eps^2-in-the-RATE")
        print("   effect can push the apparent exponent away from 2. The cleaner")
        print("   test is the PRR Fig.3 collapse of nu vs (t * eps^2).")
    else:
        print(" Power-law fit skipped (need >=2 strictly positive points).")


if __name__ == "__main__":
    main()
