#!/usr/bin/env python3
"""Regenerate all data figures with publication styling (skill.md Workflow 2).

Ocean Dusk palette, Times serif, polished rcParams; exports PDF (vector) to
figures/ and 300-DPI PNG into sn-article-template/ (same filenames the .tex uses).
No DEM re-runs: material-point figures re-integrate the fast unified-law ODE;
everything else loads the cached result JSONs.
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEM, TEX, FIG = os.path.join(ROOT, "dem"), os.path.join(ROOT, "sn-article-template"), os.path.join(ROOT, "figures")
sys.path.insert(0, DEM)
import unified_law as U          # expm/dexp/integrate/kelvin_iso
import out_of_sample as OOS      # avg_disc/continuum_traj (only JSON used here)

# ----- publication style (skill.md template, Ocean Dusk) -----
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.5, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.labelsize": 10, "legend.fontsize": 8, "legend.frameon": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.15, "grid.linestyle": "-",
    "lines.linewidth": 1.8, "lines.markersize": 4.5, "axes.axisbelow": True,
})
TEAL, GOLD, ORANGE, CORAL, DEEP = "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51", "#264653"
BLUE, GRAY = "#0072B2", "#9AA7B0"
OUR = CORAL


def save(fig, name):
    fig.tight_layout(pad=0.6)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(TEX, name + ".png"), dpi=300)
    print("wrote", name + ".pdf/.png")
    plt.close(fig)


def jload(p): return json.load(open(os.path.join(DEM, p)))


def med_ci(v):
    v = np.array([x for x in v if np.isfinite(x)]); m = np.median(v)
    rng = np.random.default_rng(7); bs = [np.median(rng.choice(v, v.size)) for _ in range(2000)]
    return m, m - np.percentile(bs, 2.5), np.percentile(bs, 97.5) - m


# ---- Fig: results (Stage-1 gate + Stage-2 shear) ----
def fig_results():
    gate, shear = jload("gate_fast_16seed.json"), jload("shear_test_results_20seed.json")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
    Ns = sorted(int(k) for k in gate["per_size"]); m=[];lo=[];hi=[]
    for n in Ns:
        a,b,c = med_ci([cl["Rext"]["0.1"] for cl in gate["cells"] if cl["N"]==n]); m.append(a);lo.append(b);hi.append(c)
    ax[0].errorbar(Ns, m, yerr=[lo,hi], fmt="o-", capsize=3, color=DEEP, mfc=TEAL, mec=DEEP)
    ax[0].axhline(1.0, ls="--", lw=1.2, color=GRAY, label="scalar damage ($R{=}1$)")
    ax[0].set_xscale("log"); ax[0].set_xlabel("network size $N$"); ax[0].set_ylabel(r"median $R_{\log}$")
    ax[0].set_title("(a) Stage 1: mode-selectivity"); ax[0].set_ylim(0.8, 2.6); ax[0].legend(loc="upper right")
    conds=[("iso_0.03","iso\ncontrol"),("shear_0.03","shear\n0.03"),("shear_0.05","shear\n0.05")]
    vals=[shear["table"][f"N1600_{k}"]["dsplit"][0] for k,_ in conds]
    cis=[shear["table"][f"N1600_{k}"]["dsplit"][1] for k,_ in conds]
    ax[1].bar(range(3), vals, yerr=cis, capsize=4, color=[GRAY,TEAL,CORAL], edgecolor="white", lw=0.6)
    ax[1].axhline(0.0, color="#444", lw=0.8); ax[1].set_xticks(range(3)); ax[1].set_xticklabels([l for _,l in conds])
    ax[1].set_ylabel(r"directional split $\Delta[\nu_\parallel-\nu_\perp]$")
    ax[1].set_title(r"(b) Stage 2: shear anisotropy ($p{=}1.9{\times}10^{-6}$)")
    save(fig, "results_figure")


# ---- Fig: calibration ----
def fig_calib():
    cal = jload("calibration_results.json"); rows = cal["rows"]
    e=np.array([r["e"] for r in rows]); dB=np.array([r["dB"] for r in rows]); dBc=np.array([r["dB_ci"] for r in rows])
    dG=np.array([r["dG"] for r in rows]); dGc=np.array([r["dG_ci"] for r in rows]); e2=e**2
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    ax.errorbar(e2, dB, yerr=dBc, fmt="o", capsize=3, color=CORAL, label=r"$B_g-B^*$ (bulk)")
    ax.errorbar(e2, dG, yerr=dGc, fmt="s", capsize=3, color=TEAL, label=r"$G_g-G^*$ (shear)")
    sl=np.sum(e2*dB)/np.sum(e2*e2); xx=np.linspace(0,e2.max()*1.05,50)
    ax.plot(xx, sl*xx, "--", lw=1.2, color=CORAL, alpha=0.7, label="quadratic onset")
    ax.set_xlabel(r"$\epsilon_{\rm train}^2$"); ax.set_ylabel(r"target shift $C_g-C^*$")
    ax.set_title(r"Calibration ($p_B{=}1.68$, $\kappa_G/\kappa_B{=}3.9$)"); ax.legend()
    save(fig, "calib_figure")


# ---- Fig: unified law (finite R_log + gamma^3 split) ----
def fig_unified():
    Cg=U.kelvin_iso(0.184,0.0905); kB,kG,ad=0.02,0.05,1.5
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
    rec,R=U.integrate("iso",0.05,Cg,kB,kG,ad); t=np.linspace(0,1,len(rec["B"]))
    ax[0].plot(t, rec["B"]/rec["B"][0], color=CORAL, label="$B/B_g$ (bulk)")
    ax[0].plot(t, rec["G"]/rec["G"][0], color=TEAL, label="$G/G_g$ (shear)")
    ax[0].set_xlabel("normalized aging time"); ax[0].set_ylabel("modulus / ground state")
    ax[0].set_title(f"(a) Hydrostatic: $G$ ages, $R_{{\\log}}{{=}}{R:.2f}$"); ax[0].legend()
    amps=np.array([0.02,0.03,0.05,0.08,0.12,0.16]); coup=[]
    for a in amps: r,_=U.integrate("shear",a,Cg,kB,kG,ad); coup.append(abs(r["coupling"][-1]))
    coup=np.array(coup)
    ax[1].loglog(amps, coup, "o-", color=CORAL, label="coupling")
    ax[1].loglog(amps, coup[2]*(amps/0.05)**3, "--", lw=1.2, color=GRAY, label=r"$\gamma^3$")
    ax[1].set_xlabel(r"shear amplitude $\gamma$"); ax[1].set_ylabel("normal-shear coupling")
    ax[1].set_title(r"(b) Pure-shear split $\propto\gamma^3$ (slope 2.96)"); ax[1].legend()
    save(fig, "unified_figure")


# ---- Fig: tensordemo (full tensor + dissipation) ----
def fig_tensordemo():
    Cg=U.kelvin_iso(0.184,0.0905); kB,kG,ad=0.02,0.05,1.5
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
    tr,_=U.integrate("mixed",0.06,Cg,kB,kG,ad); t=np.linspace(0,1,len(tr["B"]))
    ax[0].plot(t, tr["B"], color=CORAL, label="$B$ (bulk)")
    ax[0].plot(t, tr["G"], color=TEAL, label="$G$ (shear)")
    ax[0].plot(t, tr["split"], color=GOLD, label=r"split $\nu_\parallel{-}\nu_\perp$")
    ax[0].plot(t, tr["coupling"], color=ORANGE, label="coupling")
    ax[0].plot(t, tr["mineig"], "--", color=GRAY, label=r"min Kelvin eig")
    ax[0].axhline(0, color="#444", lw=0.6); ax[0].set_xlabel("normalized aging time")
    ax[0].set_title("(a) Full-tensor evolution (mixed)"); ax[0].legend(ncol=2, fontsize=7)
    for mode,amp,c in [("iso",0.06,CORAL),("shear",0.10,TEAL),("mixed",0.06,DEEP)]:
        r,_=U.integrate(mode,amp,Cg,kB,kG,ad)
        ax[1].plot(np.linspace(0,1,len(r["psi"])), r["psi"]-r["psi"][-1], color=c, label=mode)
    ax[1].set_xlabel("normalized aging time"); ax[1].set_ylabel(r"$\psi(t)-\psi_\infty$")
    ax[1].set_yscale("log"); ax[1].set_title(r"(b) Free energy $\downarrow$ monotonically"); ax[1].legend()
    save(fig, "tensordemo_figure")


# ---- Fig: out-of-sample ----
def fig_oos():
    d = jload("out_of_sample_results.json")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for axi,(mode,title) in zip(ax, [("reduced","(a) Reduced-load (unseen)"),("mixed","(b) Mixed compression-shear (unseen)")]):
        r=d[mode]; s=np.array(r["step"])
        axi.plot(s, r["disc_B"], "o", color=CORAL, ms=3.5, label="discrete $B$")
        axi.plot(s, r["cont_B"], "-", color=CORAL, label="continuum $B$")
        axi.plot(s, r["disc_G"], "s", color=TEAL, ms=3.5, label="discrete $G$")
        axi.plot(s, r["cont_G"], "-", color=TEAL, label="continuum $G$")
        axi.set_xlabel("aging step"); axi.set_title(title+f"\nRMSE$/X_g$: $B$ {r['rmse_B']:.3f}, $G$ {r['rmse_G']:.3f}")
        axi.legend(ncol=2, fontsize=7)
    ax[0].set_ylabel("modulus")
    save(fig, "outofsample_figure")


# ---- Fig: graded metamaterial (fem_demo) ----
def fig_fem():
    d = jload("fem_unified.json"); xs=np.array(d["xs"]); B=np.array(d["B"]); G=np.array(d["G"]); nu=np.array(d["nu"])
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax[0].plot(xs, B, "o-", color=CORAL, label="$B(x)$ bulk")
    ax[0].plot(xs, G, "s-", color=TEAL, label="$G(x)$ shear")
    ax[0].set_xlabel(r"position $x$ (graded training $e(x)$)"); ax[0].set_ylabel("trained modulus")
    ax[0].set_title("(a) Graded trained moduli"); ax[0].legend()
    ax[1].plot(xs, nu, "o-", color=DEEP)
    ax[1].axhline(0, ls="--", lw=1.2, color=GRAY, label="auxetic threshold")
    ax[1].set_xlabel(r"position $x$"); ax[1].set_ylabel(r"trained Poisson ratio $\nu(x)$")
    ax[1].set_title(f"(b) Designed Poisson field: ${nu.max():+.2f}\\to{nu.min():+.2f}$"); ax[1].legend()
    save(fig, "fem_demo")


if __name__ == "__main__":
    fig_results(); fig_calib(); fig_unified(); fig_tensordemo(); fig_oos(); fig_fem()
    print("done.")
