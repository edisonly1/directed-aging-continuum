"""
gate_production.py
==================
Production-scale gate -> decision decision.

This turns the quick test gate into a defensible decision by addressing the two
ways the naive endpoint R_log can lie:

  (A) OVER-AGING / MARGINALITY CONFOUND. The aging rule softens bonds toward a
      floor k_min; aged far enough, the network approaches the isostatic point
      where ALL moduli collapse together (generic rigidity loss), masking the
      directed-aging mode-selectivity. The CLEAN signal is in the *small-extent*
      (near-linear-response) aging, before marginality. We therefore report
      R_log as a function of aging EXTENT e_B = |log(B0/B(t))|, not just at the
      endpoint, and use the small-extent value for the decision.

  (B) FINITE-SIZE FLUCTUATIONS. Under ideal hydrostatic strain the mean-field
      theory predicts ONLY B ages (R_log -> inf); a finite R_log is set by
      disorder-induced deviatoric strain fluctuations that shrink with system
      size. We run a finite-size study R_log(N) over several N and >=5 seeds
      with confidence intervals, and report the trend.

Plus the integrator-validity prerequisite:
  (0) dt-CONVERGENCE of the explicit-Euler aging integrator. If halving dt moves
      the B(t) trajectory, the exp-vs-log verdict (and everything else) is junk.

And the second closure go/no-go:
  (C) B(t) time-dependence: exponential (single-tau closure viable) vs
      logarithmic (single-tau FAILS -> relaxation spectrum required).

Run:  python gate_production.py            # full study (slow; minutes)
      python gate_production.py --quick    # small/fast sanity configuration
"""

from __future__ import annotations

import argparse
import json
import numpy as np

from network import generate_network
from mechanics import relax, virial_stress
from gate import fit_exponential, fit_logarithmic
from aging import training_F, age_step


# ----------------------------------------------------------------------------
# Fast moduli (stress method only; energy cross-check already validated to
# machine precision in mechanics.measure_moduli, so we drop it here for speed).
# ----------------------------------------------------------------------------
def measure_light(net, strain=1e-4, tol=1e-10):
    u_ref, _ = relax(net, F=np.eye(2), tol=tol)

    def relaxed_stress(F):
        u, _ = relax(net, F=F, u0=u_ref, tol=tol)
        return virial_stress(net, u, F)

    I = np.eye(2)
    vp = relaxed_stress((1.0 + strain) * I)
    vm = relaxed_stress((1.0 - strain) * I)
    B = (vp[0, 0] + vp[1, 1] - vm[0, 0] - vm[1, 1]) / (4.0 * (2.0 * strain))

    Fs = np.eye(2); Fs[0, 1] = strain; Fs[1, 0] = strain
    sp = relaxed_stress(Fs)
    Fs2 = np.eye(2); Fs2[0, 1] = -strain; Fs2[1, 0] = -strain
    sm = relaxed_stress(Fs2)
    G = (sp[0, 1] - sm[0, 1]) / (2.0 * (2.0 * strain))

    nu = (B - G) / (B + G) if (B + G) != 0 else float("nan")
    return {"B": float(B), "G": float(G), "nu": float(nu)}


# ----------------------------------------------------------------------------
# Aging trajectory with fine early sampling (for the extent-resolved R_log).
# ----------------------------------------------------------------------------
def aging_trajectory(net, mode="iso", amp=0.02, t_max=60.0, n_steps=240,
                     alpha=0.05, k_min=1e-3, n_samples=26, relax_tol=1e-10,
                     meas_strain=1e-4):
    """Age in place; return dict of arrays t,B,G,nu plus the fresh moduli."""
    fresh = measure_light(net, strain=meas_strain, tol=relax_tol)
    F = training_F(mode, amp)
    u, _ = relax(net, F=F, tol=relax_tol)
    dt = t_max / n_steps

    # log-spaced sample steps -> dense at early times (where the clean signal is)
    sample_steps = np.unique(
        np.round(np.logspace(0, np.log10(n_steps), n_samples)).astype(int))

    out = {"t": [], "B": [], "G": [], "nu": []}
    for step in range(1, n_steps + 1):
        u, _ = age_step(net, F, u, dt, alpha=alpha, activity=1.0,
                        direction="soften", k_min=k_min, relax_tol=relax_tol)
        if step in sample_steps:
            m = measure_light(net, strain=meas_strain, tol=relax_tol)
            out["t"].append(step * dt)
            out["B"].append(m["B"]); out["G"].append(m["G"]); out["nu"].append(m["nu"])
    traj = {k: np.asarray(v) for k, v in out.items()}
    traj["B0"] = fresh["B"]; traj["G0"] = fresh["G"]; traj["nu0"] = fresh["nu"]
    return traj


def r_log_at_extents(traj, extents=(0.1, 0.25, 0.5, 1.0)):
    """R_log = |log(B0/B)| / (|log(G0/G)| + eps) evaluated at the first sample
    where the bulk aging extent e_B = |log(B0/B)| crosses each target.
    Returns {extent: (R, e_B_actual, e_G_actual, idx)} and the endpoint value."""
    B0, G0 = traj["B0"], traj["G0"]
    B, G = traj["B"], traj["G"]
    good = (B > 0) & (G > 0)
    eB = np.full_like(B, np.nan)
    eG = np.full_like(G, np.nan)
    eB[good] = np.abs(np.log(B0 / B[good]))
    eG[good] = np.abs(np.log(G0 / G[good]))
    res = {}
    for tgt in extents:
        idx = np.argmax(eB >= tgt) if np.any(eB >= tgt) else None
        if idx is None:
            res[tgt] = None
        else:
            R = eB[idx] / (eG[idx] + 1e-9)
            res[tgt] = (float(R), float(eB[idx]), float(eG[idx]), int(idx))
    R_end = float(eB[-1] / (eG[-1] + 1e-9)) if good[-1] else float("nan")
    return res, R_end, eB, eG


# ----------------------------------------------------------------------------
# (0) dt-convergence
# ----------------------------------------------------------------------------
def dt_convergence(nodes=300, z=4.5, seed=1, mode="iso", amp=0.02,
                   t_max=60.0, alpha=0.05, n_steps_list=(120, 240, 480),
                   relax_tol=1e-10):
    print("=" * 72)
    print("(0) dt-CONVERGENCE  (explicit-Euler aging integrator)")
    print("=" * 72)
    trajs = []
    for ns in n_steps_list:
        net = generate_network(n_nodes=nodes, z_target=z, seed=seed)
        tr = aging_trajectory(net, mode=mode, amp=amp, t_max=t_max, n_steps=ns,
                              alpha=alpha, n_samples=24, relax_tol=relax_tol)
        res, R_end, _, _ = r_log_at_extents(tr, (0.1,))
        R10 = res[0.1][0] if res[0.1] is not None else float("nan")
        trajs.append((ns, tr, R10))
        print(f"  n_steps={ns:4d} (dt={t_max/ns:.4f}): "
              f"B {tr['B0']:.4e}->{tr['B'][-1]:.4e}  "
              f"G {tr['G0']:.4e}->{tr['G'][-1]:.4e}  nu_end={tr['nu'][-1]:+.3f}  "
              f"R@0.10={R10:.3f}")
    # endpoint (deep-aging) sensitivity
    ns_c, tr_c, R10_c = trajs[0]
    ns_f, tr_f, R10_f = trajs[-1]
    relB = abs(tr_f["B"][-1] - tr_c["B"][-1]) / (abs(tr_f["B"][-1]) + 1e-30)
    relG = abs(tr_f["G"][-1] - tr_c["G"][-1]) / (abs(tr_f["G"][-1]) + 1e-30)
    # DECISION-RELEVANT sensitivity: the small-extent R@0.10 (reached before marginality)
    relR10 = abs(R10_f - R10_c) / (abs(R10_f) + 1e-30)
    endpoint_conv = (relB < 0.05) and (relG < 0.05)
    decision_conv = relR10 < 0.05
    print(f"  endpoint (deep-aging) rel. change coarse->fine: B {relB:.1%}, G {relG:.1%}  "
          f"({'converged' if endpoint_conv else 'NOT (stiff near marginality)'})")
    print(f"  DECISION-RELEVANT R@0.10 rel. change coarse->fine: {relR10:.1%}  "
          f"({'CONVERGED (<5%)' if decision_conv else 'NOT converged -- reduce dt'})")
    print(f"  => the decision rests on R@0.10, which is {'dt-ROBUST' if decision_conv else 'dt-SENSITIVE'}.")
    return {"endpoint_converged": bool(endpoint_conv),
            "decision_converged": bool(decision_conv),
            "relB": relB, "relG": relG, "relR10": relR10,
            "R10_by_steps": [(ns, r) for ns, _, r in trajs],
            "n_steps_list": list(n_steps_list)}


# ----------------------------------------------------------------------------
# (A)+(B) finite-size, extent-resolved R_log study
# ----------------------------------------------------------------------------
def finite_size_study(sizes, seeds, z=4.5, mode="iso", amp=0.02, t_max=60.0,
                      n_steps=240, alpha=0.05, relax_tol=1e-10,
                      extents=(0.1, 0.25, 0.5, 1.0)):
    print("=" * 72)
    print("(A,B) FINITE-SIZE, EXTENT-RESOLVED R_log STUDY")
    print(f"      sizes(nodes)={sizes}  seeds={seeds}  mode={mode}  amp={amp}")
    print("=" * 72)
    per_size = {}
    longest = None   # keep one long trajectory (largest size, first seed) for B(t) fit
    for nN in sizes:
        rows = {e: [] for e in extents}
        rows["end"] = []
        nu_shifts = []
        zvals = []
        for sd in seeds:
            net = generate_network(n_nodes=nN, z_target=z, seed=sd)
            zvals.append(net.z)
            tr = aging_trajectory(net, mode=mode, amp=amp, t_max=t_max,
                                  n_steps=n_steps, alpha=alpha,
                                  n_samples=26, relax_tol=relax_tol)
            res, R_end, eB, eG = r_log_at_extents(tr, extents)
            for e in extents:
                if res[e] is not None:
                    rows[e].append(res[e][0])
            rows["end"].append(R_end)
            nu_shifts.append(tr["nu"][-1] - tr["nu0"])
            if longest is None:
                longest = tr
        def stat(xs):
            xs = np.asarray([x for x in xs if np.isfinite(x)])
            if xs.size == 0:
                return (float("nan"), float("nan"), 0)
            m = float(np.mean(xs)); sd = float(np.std(xs, ddof=1)) if xs.size > 1 else 0.0
            ci = 1.96 * sd / np.sqrt(xs.size)   # normal-approx 95% CI on the mean
            return (m, ci, xs.size)
        summ = {("R@%.2f" % e): stat(rows[e]) for e in extents}
        summ["R@end"] = stat(rows["end"])
        summ["dnu"] = stat(nu_shifts)
        per_size[nN] = {"z_mean": float(np.mean(zvals)), "summ": summ,
                        "raw": {str(e): rows[e] for e in extents} | {"end": rows["end"]}}
        line = f"  N={nN:5d} (z~{np.mean(zvals):.3f}): "
        for e in extents:
            m, ci, n = summ["R@%.2f" % e]
            line += f"R@{e:.2f}={m:.2f}+/-{ci:.2f} "
        me, cie, _ = summ["R@end"]; dn, dnci, _ = summ["dnu"]
        line += f"| R@end={me:.2f}+/-{cie:.2f} | dnu={dn:+.3f}+/-{dnci:.3f}"
        print(line)
    return per_size, longest


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Production gate")
    p.add_argument("--quick", action="store_true", help="small/fast configuration")
    p.add_argument("--mode", choices=["iso", "uniaxial", "shear"], default="iso")
    p.add_argument("--amp", type=float, default=0.02)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--tmax", type=float, default=60.0)
    p.add_argument("--nsteps", type=int, default=240)
    p.add_argument("--out", type=str, default="gate_production_results.json")
    args = p.parse_args()

    if args.quick:
        sizes = [150, 300]; seeds = [1, 2, 3]
        dt_steps = (60, 120)
        nsteps = 120
    else:
        sizes = [200, 450, 800, 1250]; seeds = [1, 2, 3, 4, 5]
        dt_steps = (120, 240, 480)
        nsteps = args.nsteps

    extents = (0.1, 0.25, 0.5, 1.0)

    dtc = dt_convergence(nodes=300 if not args.quick else 150, mode=args.mode,
                         amp=args.amp, t_max=args.tmax, alpha=args.alpha,
                         n_steps_list=dt_steps)
    print()
    per_size, longest = finite_size_study(
        sizes, seeds, mode=args.mode, amp=args.amp, t_max=args.tmax,
        n_steps=nsteps, alpha=args.alpha, extents=extents)

    # (C) B(t) exp vs log on the longest/largest trajectory
    print()
    print("=" * 72)
    print("(C) B(t) TIME-DEPENDENCE  (single-tau vs relaxation spectrum)")
    print("=" * 72)
    t, B = longest["t"], longest["B"]
    ep, esse, _ = fit_exponential(t, B)
    lp, lsse, _ = fit_logarithmic(t, B)
    better = "exponential" if esse < lsse else "logarithmic"
    print(f"  exp SSE={esse:.3e}  log SSE={lsse:.3e}  ->  '{better}' fits better")
    print(f"  (over t in [{t.min():.2f},{t.max():.2f}], "
          f"{np.log10(t.max()/max(t.min(),1e-9)):.1f} decades; "
          f"more decades needed for a firm verdict)")

    # ---------------- DECISION ----------------
    print()
    print("#" * 72)
    print("GO / NO-GO DECISION")
    print("#" * 72)
    # use the largest N at the smallest (cleanest) extent
    Nmax = max(per_size)
    R_small = per_size[Nmax]["summ"]["R@0.10"][0]
    R_end = per_size[Nmax]["summ"]["R@end"][0]
    dnu = per_size[Nmax]["summ"]["dnu"][0]
    # trend of small-extent R with N
    R_by_N = [(N, per_size[N]["summ"]["R@0.10"][0]) for N in sorted(per_size)]
    print(f"  small-extent R_log@0.10 vs N: " +
          "  ".join(f"N{n}={r:.2f}" for n, r in R_by_N))
    print(f"  largest N={Nmax}: R@0.10={R_small:.2f}  R@end={R_end:.2f}  dnu={dnu:+.3f}")
    print(f"  integrator: decision-relevant(R@0.10) converged={dtc['decision_converged']}, "
          f"endpoint converged={dtc['endpoint_converged']}")
    verdict = []
    if not dtc["decision_converged"]:
        verdict.append("REFINE: the decision metric R@0.10 is not dt-converged; tighten dt before trusting it.")
    elif not dtc["endpoint_converged"]:
        verdict.append("OK: endpoint is dt-sensitive (stiff near marginality) but the DECISION metric "
                       "R@0.10 is dt-robust, so the verdict stands.")
    if np.isfinite(R_small) and R_small >= 2.0 and dnu < -0.02:
        verdict.append("GO (tensorial): clean small-extent mode-selectivity (R>=2) with auxetic shift.")
    elif np.isfinite(R_small) and R_small >= 1.3 and dnu < -0.02:
        verdict.append("LEAN GO (two-scalar at least): mode-selective (R>1) + auxetic; "
                       "tensor needs the shear-anisotropy blind test (nu_par != nu_perp).")
    elif np.isfinite(R_small) and R_small < 1.2:
        verdict.append("LEAN STOP (scalar): B and G co-relax even at small extent; "
                       "scalar damage may suffice. Confirm at larger N before publishing a negative.")
    else:
        verdict.append("INCONCLUSIVE: R_log near 1; extend N and decades.")
    if R_end < R_small - 0.3:
        verdict.append(f"NOTE: R decays with aging extent ({R_small:.2f}->{R_end:.2f}) -- "
                       "the endpoint UNDER-reads selectivity (marginality dilution), as predicted.")
    for v in verdict:
        print("  * " + v)
    print("#" * 72)

    # persist
    out = {"dt_convergence": dtc,
           "per_size": {str(k): v["summ"] for k, v in per_size.items()},
           "z_by_size": {str(k): per_size[k]["z_mean"] for k in per_size},
           "Bt_fit": {"exp_sse": esse, "log_sse": lsse, "better": better,
                      "t_min": float(t.min()), "t_max": float(t.max())},
           "verdict": verdict}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nresults -> {args.out}")


if __name__ == "__main__":
    main()
