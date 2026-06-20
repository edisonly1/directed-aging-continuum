# Directed aging as a relaxing stiffness tensor

This is the code and data behind our paper,

> **A continuum internal-variable model for the bond-stiffness channel of directed aging**
> Edison Yang and Neel Marripalapu (2026).

## What this is about

"Directed aging" is a neat experimental fact: if you take a disordered solid — a
spring network, or a foam — and hold it squished in some shape while it slowly
relaxes, it starts to *like* that shape. Its elastic response drifts toward the load
you trained it with, and if you compress it enough it can even become auxetic
(negative Poisson's ratio). Pashine, Hexner, Liu and Nagel showed this a few years
ago, and pretty much every model since has worked at the level of individual springs.

We wanted to ask whether you can describe the same physics as a *continuum* field
theory instead — one where the whole stiffness tensor **C(x,t)** is a state variable
that relaxes, rather than tracking every bond. The short version: in its mean-field
limit it works cleanly and obeys the second law (it's a generalized standard material
written in log-modulus coordinates, so the stiffness can never leave the
positive-definite cone). To get the *amount* of mode-selectivity that the real
disordered networks show, we add a phenomenological disorder term on top, which we're
upfront about being fitted rather than derived.

This repo has everything we used to check that: the discrete spring-network
simulations, the continuum solvers, and all the calibration and validation runs.

## Getting around the repo

- **`dem/`** — the heart of it. The 2D disordered spring network, a fast mechanics
  backend (`fastmech.py`, numba + a sparse Newton solver), the continuum
  material-point law (`unified_law.py`), a little finite-element solver we wrote
  ourselves (`fem.py`), and the drivers that run the actual experiments. There's a
  more detailed [`dem/README.md`](dem/README.md) in there.
- **`data/`** — the raw per-seed CSVs that the figures and numbers come from.
- **`figures/`** — scripts that make the paper figures, plus the PDF outputs.
- **`analysis/`** — `scaling_analysis.py`, the little script that checks the
  Δν ∝ ε² scaling against the published data.
- **`reproduce_all.sh`** — runs everything end to end with fixed seeds.
- **`environment.yml`** — the exact package versions we used.

## Reproducing our results

Everything is deterministic (we seed all the randomness with plain integers — no
wall-clock seeds), so you should get the same numbers we did.

```bash
conda env create -f environment.yml
conda activate directed-aging
bash reproduce_all.sh
```

That runs, in order: a check that the fast mechanics backend agrees with a slower
reference solver, the Stage-1 mode-selectivity gate (16 seeds), the Stage-2
shear-anisotropy test (20 seeds, with an exact permutation test), the calibration
sweep, the channel-fraction decomposition, a robustness sweep, the stats and
figures, and finally an energy audit of the coupled finite-element run.

If you'd rather poke at one piece:

```bash
cd dem
python fastmech.py           # sanity-check the mechanics (agrees with L-BFGS to <1e-5)
python gate_fast.py          # Stage 1: does B age faster than G? (mode selectivity)
python shear_test.py         # Stage 2: does shear training leave a directional memory?
python unified_law.py        # the full-tensor continuum law at a material point
python fem.py                # grade a "trained" Poisson-ratio field across a specimen
python bvp_energy_audit.py   # check the coupled solve descends the aging potential
```

## What you'll need

Python 3.13 with NumPy, SciPy, Matplotlib and Numba. The exact versions are pinned in
`environment.yml`.

## Citing

There's a `CITATION.cff` if you want to cite the code; please cite the paper itself
once it's out (we'll add the DOI here then).

## License

MIT — see [`LICENSE`](LICENSE). Use it for whatever you like.
