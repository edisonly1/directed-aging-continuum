"""
extra_stats.py
==============
(#2) Direct test of the scalar-damage null H0: median(R_log)=1 vs HA: >1, with a
robust sign test (insensitive to the per-seed division outlier), Wilcoxon on
log R (compresses the outlier), fraction of seeds with R>1, and a bootstrap
median CI.
(#3) Calibration model comparison for the target shift dB*(eps): free power M1,
fixed quadratic M2, saturating quadratic M3, with AIC and a held-out
(fit-3-predict-2) test.
"""
import json
import numpy as np
from scipy import stats, optimize

# ---------------- #2: R_log > 1 test ----------------
g = json.load(open("gate_fast_16seed.json"))
print("=" * 68)
print("(#2) SCALAR-DAMAGE NULL  H0: median R_log@0.10 = 1   vs   HA: > 1")
print("=" * 68)
allR = []
for n in sorted(int(k) for k in g["per_size"]):
    R = np.array([c["Rext"]["0.1"] for c in g["cells"] if c["N"] == n])
    R = R[np.isfinite(R)]
    allR.append(R)
    frac = np.mean(R > 1.0)
    # robust sign test: # seeds with R>1 vs Binomial(n,0.5)
    k = int(np.sum(R > 1.0)); m = R.size
    p_sign = stats.binomtest(k, m, 0.5, alternative="greater").pvalue
    # Wilcoxon signed-rank on log R (median logR>0  <=>  median R>1)
    try:
        p_wil = stats.wilcoxon(np.log(R), alternative="greater").pvalue
    except Exception:
        p_wil = float("nan")
    # bootstrap median CI
    rng = np.random.default_rng(11)
    bs = [np.median(rng.choice(R, R.size)) for _ in range(5000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"  N={n:5d} (n={m}): median={np.median(R):.2f} [{lo:.2f},{hi:.2f}]  "
          f"frac(R>1)={frac:.0%}  sign p={p_sign:.1e}  Wilcoxon(logR) p={p_wil:.1e}")
Rpool = np.concatenate(allR)
kp = int(np.sum(Rpool > 1)); mp = Rpool.size
print(f"  POOLED (n={mp}): median={np.median(Rpool):.2f}  frac(R>1)={kp/mp:.0%}  "
      f"sign p={stats.binomtest(kp, mp, 0.5, alternative='greater').pvalue:.1e}")

# ---------------- #3: calibration model comparison ----------------
c = json.load(open("calibration_results.json"))
rows = sorted(c["rows"], key=lambda r: r["e"])
e = np.array([r["e"] for r in rows]); dB = np.array([r["dB"] for r in rows])
sig = np.array([max(r["dB_ci"], 1e-6) for r in rows])    # 95% CI ~ weights
print("\n" + "=" * 68)
print("(#3) CALIBRATION MODEL COMPARISON for target shift  dB*(eps)")
print("=" * 68)

def aic(sse, n, k):
    return n * np.log(sse / n) + 2 * k

def fit_report(name, f, p0, k):
    popt, pcov = optimize.curve_fit(f, e, dB, p0=p0, sigma=sig, absolute_sigma=False, maxfev=20000)
    pred = f(e, *popt); sse = float(np.sum((dB - pred) ** 2))
    perr = np.sqrt(np.diag(pcov))
    return name, popt, perr, sse, aic(sse, e.size, k)

M1 = fit_report("M1 free power  A*e^p", lambda x, A, p: A * x**p, [1.0, 2.0], 2)
M2 = fit_report("M2 fixed quad  A*e^2", lambda x, A: A * x**2, [1.0], 1)
M3 = fit_report("M3 sat. quad   A*e^2/(1+(e/ec)^2)",
                lambda x, A, ec: A * x**2 / (1 + (x / ec)**2), [1.0, 0.03], 2)
for name, popt, perr, sse, a in (M1, M2, M3):
    ps = ", ".join(f"{v:.3g}+/-{s:.2g}" for v, s in zip(popt, perr))
    print(f"  {name:34s}: params=({ps})  SSE={sse:.2e}  AIC={a:.1f}")
pexp = M1[1][1]; pexp_se = M1[2][1]
print(f"  free-power exponent p_B = {pexp:.2f} +/- {pexp_se:.2f}  "
      f"(quadratic p=2 is {'within' if abs(pexp-2)<2*pexp_se else 'outside'} 2 s.e.)")

# held-out: fit on 3 smallest amplitudes, predict 2 largest
def heldout(f, p0):
    tr = slice(0, 3); te = slice(3, 5)
    popt, _ = optimize.curve_fit(f, e[tr], dB[tr], p0=p0, maxfev=20000)
    pred = f(e[te], *popt)
    return float(np.sqrt(np.mean((dB[te] - pred) ** 2)) / np.mean(dB[te]))
print("  held-out (fit 3 smallest e, predict 2 largest) rel. RMSE:")
print(f"    M1 free power = {heldout(lambda x,A,p:A*x**p,[1,2]):.1%}   "
      f"M2 fixed quad = {heldout(lambda x,A:A*x**2,[1]):.1%}   "
      f"M3 sat. quad = {heldout(lambda x,A,ec:A*x**2/(1+(x/ec)**2),[1,0.03]):.1%}")

out = {"R_test": {"pooled_median": float(np.median(Rpool)),
                  "pooled_frac_gt1": kp/mp,
                  "pooled_sign_p": float(stats.binomtest(kp, mp, 0.5, alternative='greater').pvalue)},
       "calib": {"p_B": float(pexp), "p_B_se": float(pexp_se),
                 "AIC": {"M1": M1[4], "M2": M2[4], "M3": M3[4]}}}
json.dump(out, open("extra_stats_results.json", "w"), indent=2, default=float)
print("\nresults -> extra_stats_results.json")
