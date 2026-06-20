"""Generate the publication figures from the result JSONs.

Split into two figures for legibility:
  results_figure.png : (a) Stage-1 gate, (b) Stage-2 shear   [Section 3]
  calib_figure.png   : calibration target shift vs eps^2     [Section 4]
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 15, "axes.titlesize": 14, "axes.labelsize": 16,
                     "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12,
                     "lines.markersize": 8, "lines.linewidth": 2.0})

gate = json.load(open("gate_fast_16seed.json"))
cal = json.load(open("calibration_results.json"))
shear = json.load(open("shear_test_results_20seed.json"))

# ===================== FIGURE 1 (Section 3): gate + shear =====================
figR, ax = plt.subplots(1, 2, figsize=(13, 5.4))

# --- Panel A: gate R@0.10 vs N (MEDIAN over seeds) ---
def med_ci(vals):
    v = np.array([x for x in vals if np.isfinite(x)])
    med = np.median(v)
    rng = np.random.default_rng(7)
    bs = [np.median(rng.choice(v, v.size)) for _ in range(2000)]
    return med, med - np.percentile(bs, 2.5), np.percentile(bs, 97.5) - med
Ns = sorted(int(k) for k in gate["per_size"])
meds, los, his = [], [], []
for n in Ns:
    vals = [c["Rext"]["0.1"] for c in gate["cells"] if c["N"] == n]
    m, lo, hi = med_ci(vals); meds.append(m); los.append(lo); his.append(hi)
ax[0].errorbar(Ns, meds, yerr=[los, his], fmt="o-", capsize=5, color="C0")
ax[0].axhline(1.0, ls="--", color="grey", label="scalar damage (R=1)")
ax[0].set_xscale("log")
ax[0].set_xlabel("network size N (nodes)")
ax[0].set_ylabel(r"median $R_{\log}=|\Delta\log B|/|\Delta\log G|$")
ax[0].set_title("(a) Stage 1: mode-selectivity\n(finite plateau ~1.7 over simulated sizes)")
ax[0].set_ylim(0.8, 2.6)
ax[0].legend()

# --- Panel B: shear directional split vs iso null (N=1600) ---
conds = [("iso_0.03", "iso\ncontrol"), ("shear_0.03", "shear\n@0.03"), ("shear_0.05", "shear\n@0.05")]
vals = [shear["table"][f"N1600_{k}"]["dsplit"][0] for k, _ in conds]
cis = [shear["table"][f"N1600_{k}"]["dsplit"][1] for k, _ in conds]
labels = [l for _, l in conds]
colors = ["grey", "C2", "C2"]
ax[1].bar(range(3), vals, yerr=cis, capsize=6, color=colors)
ax[1].axhline(0.0, color="k", lw=0.8)
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(labels)
ax[1].set_ylabel(r"directional split $\Delta[\nu_\parallel-\nu_\perp]$")
ax[1].set_title("(b) Stage 2: shear anisotropy (N=1600, 20 seeds)\n"
                r"exact permutation $p=1.9\times10^{-6}$ (shear@0.05 vs iso)")

figR.tight_layout()
figR.savefig("results_figure.png", dpi=140)
print("wrote results_figure.png")

# ===================== FIGURE 2 (Section 4): calibration =====================
figC, axc = plt.subplots(1, 1, figsize=(7.2, 5.4))
rows = cal["rows"]
e = np.array([r["e"] for r in rows])
dB = np.array([r["dB"] for r in rows]); dBci = np.array([r["dB_ci"] for r in rows])
dG = np.array([r["dG"] for r in rows]); dGci = np.array([r["dG_ci"] for r in rows])
e2 = e**2
axc.errorbar(e2, dB, yerr=dBci, fmt="o", capsize=5, color="C3", label=r"$B_g-B^*$ (bulk)")
axc.errorbar(e2, dG, yerr=dGci, fmt="s", capsize=5, color="C0", label=r"$G_g-G^*$ (shear)")
sl = np.sum(e2*dB)/np.sum(e2*e2)
xx = np.linspace(0, e2.max()*1.05, 50)
axc.plot(xx, sl*xx, "C3--", lw=1.5, label=r"quadratic onset (w/ saturation)")
axc.set_xlabel(r"$\epsilon_{\rm train}^2$")
axc.set_ylabel(r"target shift $C_g-C^*$")
axc.set_title("Calibration: quadratic-with-saturation\n"
              r"($p_B$=1.68$\pm$0.13 < 2; B shifts ~4$\times$ more than G)")
axc.legend()
figC.tight_layout()
figC.savefig("calib_figure.png", dpi=140)
print("wrote calib_figure.png")
