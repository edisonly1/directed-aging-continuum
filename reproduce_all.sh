#!/usr/bin/env bash
# Reproduce every figure, table, and reported number. Deterministic (fixed seeds).
set -e
cd dem
echo "[1/7] validate fast mechanics backend (<1e-5 vs L-BFGS)";  python fastmech.py
echo "[2/7] Stage-1 gate (16 seeds): R_log, dnu, B(t) shape";   python gate_fast.py --out gate_fast_16seed.json
echo "[3/7] Stage-2 shear (20 seeds) + permutation test";       python shear_test.py --out shear_test_results_20seed.json
echo "[4/7] calibration amplitude sweep";                       python calibrate.py --out calibration_results.json
echo "[5/7] f_C two-channel decomposition";                     python channel_test.py --out channel_results.json
echo "[6/7] robustness sweep (z, construction)";                python robustness.py
echo "[7/8] stats (R_log>1 test, model comparison), figures";   python extra_stats.py; python make_figures.py; python make_si_figure.py
echo "[8/8] operator-split energy audit (Psi balance + dt-refinement)"; python bvp_energy_audit.py
echo "DONE. Figures: dem/results_figure.png, dem/fem_demo.png, dem/si_seeds_figure.png"
