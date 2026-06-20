"""
robustness.py
=============
Robustness of the two headline results to (a) distance above isostaticity z-z_c,
(b) network construction (perturbed-triangular vs Poisson-random base), and (c)
seeds. Part A: median R@0.10 (mode-selectivity). Part B: shear directional split
+ permutation p at an alternate coordination and an alternate construction.
"""
from __future__ import annotations
import json, os
import numpy as np
from multiprocessing import Pool

from network import generate_network
from gate_fast import aging_trajectory_fast
from gate_production import r_log_at_extents
from shear_test import aging_anisotropy_trajectory, metrics_at_extent, paired_signflip_test


def _gate_cell(arg):
    z, lattice, sd, nN = arg
    net = generate_network(n_nodes=nN, z_target=z, seed=sd, lattice=lattice)
    tr = aging_trajectory_fast(net, mode="iso", amp=0.02, t_max=60.0, n_steps=240, alpha=0.05)
    res, _, _, _ = r_log_at_extents(tr, (0.1,))
    R = res[0.1][0] if res[0.1] is not None else float("nan")
    return {"z": z, "lattice": lattice, "seed": sd, "R": R,
            "dnu": float(tr["nu"][-1] - tr["nu0"]), "zmeas": net.z}


def _shear_cell(arg):
    z, lattice, sd, mode, amp, nN = arg
    net = generate_network(n_nodes=nN, z_target=z, seed=sd, lattice=lattice)
    rec = aging_anisotropy_trajectory(net, mode, amp, t_max=60.0, n_steps=200, alpha=0.05)
    m = metrics_at_extent(rec, target=0.12)
    return {"z": z, "lattice": lattice, "seed": sd, "mode": mode, "amp": amp,
            "dsplit": m["dsplit"]}


def _med(vals):
    v = np.array([x for x in vals if np.isfinite(x)])
    rng = np.random.default_rng(7)
    bs = [np.median(rng.choice(v, v.size)) for _ in range(2000)]
    return float(np.median(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    nproc = os.cpu_count()
    seeds = list(range(1, 11))
    # Part A: R@0.10 over (z, lattice)
    confs = [(4.3, "triangular"), (4.5, "triangular"), (4.7, "triangular"), (4.5, "random")]
    gridA = [(z, lat, s, 1000) for (z, lat) in confs for s in seeds]
    print(f"Part A (mode-selectivity robustness): {len(gridA)} cells on {nproc} cores ...")
    with Pool(nproc) as pool:
        A = pool.map(_gate_cell, gridA)
    print("=" * 64)
    print("R@0.10 (median, bootstrap 95% CI) and auxetic dnu")
    print("=" * 64)
    rowsA = {}
    for (z, lat) in confs:
        cs = [c for c in A if c["z"] == z and c["lattice"] == lat]
        med, lo, hi = _med([c["R"] for c in cs])
        dn = float(np.median([c["dnu"] for c in cs]))
        zmeas = float(np.mean([c["zmeas"] for c in cs]))
        rowsA[f"z{z}_{lat}"] = {"R_med": med, "R_lo": lo, "R_hi": hi, "dnu_med": dn, "z": zmeas}
        print(f"  z_target={z} ({lat:10s}, z_meas~{zmeas:.2f}): R@0.10 median={med:.2f} "
              f"[{lo:.2f},{hi:.2f}]   dnu median={dn:+.3f}")

    # Part B: shear split + permutation at an alternate z and alternate lattice
    confsB = [(4.7, "triangular"), (4.5, "random")]
    gridB = [(z, lat, s, m, a, 1200) for (z, lat) in confsB for s in seeds
             for (m, a) in [("shear", 0.05), ("iso", 0.03)]]
    print(f"\nPart B (shear-split robustness): {len(gridB)} cells ...")
    with Pool(nproc) as pool:
        B = pool.map(_shear_cell, gridB)
    print("=" * 64)
    print("shear@0.05 d_split vs iso null, paired permutation p")
    print("=" * 64)
    rowsB = {}
    for (z, lat) in confsB:
        sh = {c["seed"]: c["dsplit"] for c in B if c["z"] == z and c["lattice"] == lat and c["mode"] == "shear"}
        iso = {c["seed"]: c["dsplit"] for c in B if c["z"] == z and c["lattice"] == lat and c["mode"] == "iso"}
        paired = [sh[s] - iso[s] for s in sh if s in iso]
        mean_d, p = paired_signflip_test(paired)
        shm = float(np.mean(list(sh.values()))); isom = float(np.mean(list(iso.values())))
        rowsB[f"z{z}_{lat}"] = {"shear_mean": shm, "iso_mean": isom, "paired_mean": mean_d, "p": p}
        print(f"  z={z} ({lat:10s}): shear d_split={shm:+.4f}  iso={isom:+.4f}  "
              f"paired={mean_d:+.4f}  p={p:.4g}")

    json.dump({"gate": rowsA, "shear": rowsB}, open("robustness_results.json", "w"),
              indent=2, default=float)
    print("\nresults -> robustness_results.json")


if __name__ == "__main__":
    main()
