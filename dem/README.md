# The spring-network and continuum code

This folder has two related things: a 2D disordered spring-network simulation (the
"ground truth" we test against), and the continuum law itself (a material point and a
small finite-element solver). The spring network is our stand-in for the real
disordered solids in the directed-aging experiments.

## The main files

The discrete spring network:

- **`network.py`** — builds a periodic 2D disordered spring network. We start from a
  triangular lattice, jitter the points, do a periodic Delaunay triangulation, and
  randomly cut bonds until the mean coordination `z` sits just above the isostatic
  point `z_c = 4` (this is the regime where disordered-solid elasticity gets
  interesting).
- **`mechanics.py`** — the physics: harmonic spring energy and its gradient, relaxing
  the non-affine displacements, and reading off the bulk modulus `B`, shear modulus
  `G`, and Poisson ratio `ν = (B−G)/(B+G)`.
- **`fastmech.py`** — the same mechanics but fast (numba + a sparse Newton solver).
  This is what the production runs actually use; it agrees with the slow L-BFGS
  reference to better than 1e-5.
- **`aging.py`** — the directed-aging rule. Bonds soften in proportion to the energy
  they're storing (the original Pashine rule), while the network is held at a fixed
  strain.

The drivers that run the experiments:

- **`gate_fast.py`** — Stage 1. Age under compression and measure whether `B` ages
  faster than `G`.
- **`shear_test.py`** — Stage 2. Age under shear and check whether it leaves a
  *directional* memory (ν different along different axes).
- **`calibrate.py`** — fits the continuum parameters to the network's behavior.
- **`channel_test.py`, `robustness.py`, `recovery_test.py`, `extra_stats.py`** —
  the supporting studies (geometry-vs-stiffness split, robustness sweeps, the
  reduced-load recovery prediction, and the statistics).

The continuum law:

- **`unified_law.py`** — integrates the full fourth-order stiffness tensor at a single
  material point, in log-modulus coordinates so it stays in the positive-definite
  cone.
- **`fem.py`** — a small constant-strain-triangle finite-element solver that runs the
  same law per element, so we can "program" a graded Poisson-ratio field into a
  specimen.
- **`bvp_energy_audit.py`** — checks that the coupled finite-element solve actually
  descends the aging potential and is converged in time step.

`make_figures.py` and `make_si_figure.py` build the figures.

## Running it

Most files have a `__main__` block that runs a quick self-test or the actual
experiment:

```bash
python network.py        # prints how many nodes/bonds and the coordination z
python mechanics.py      # B, G, ν, and a stress-vs-energy-curvature consistency check
python gate_fast.py      # Stage-1 mode selectivity
python shear_test.py     # Stage-2 directional memory
```

Everything is seeded with explicit integers, so it's reproducible — no randomness
that depends on the clock.

## How to read the two main numbers

**`R_log = |Δlog B| / |Δlog G|`** is the mode-selectivity ratio.

- `R_log ≈ 1` would mean `B` and `G` age together — a plain scalar damage model would
  be enough.
- `R_log > 1` means `B` ages faster, the network drifts auxetic, and you genuinely
  need (at least) a two-modulus description. We measure ≈ 1.7.

**`f_C`** is the stiffness-vs-geometry split. Directed aging can change a network two
ways: by softening bonds, or by physically rearranging the geometry. `f_C → 1` means
the memory is mostly in the bond stiffnesses (which is the regime this fixed-geometry
theory is meant for); as geometry takes over, you'd need a different kind of model.

## A couple of honest notes

- We measure the selectivity ratio at *small* aging extent. If you over-age the
  network it drifts toward marginality and all the moduli collapse together, which
  washes out the effect — so the interesting measurement is early on.
- Near the isostatic point (`z → 4`) the relaxation gets stiff/ill-conditioned. If
  you push `z` very low, tighten the solver tolerance and keep an eye on the
  consistency checks.
- The continuum modulus is read straight from the log-stiffness `C(z)`. The disorder
  closure (the `q` term that makes `G` age under pure compression) is fitted, not
  derived — the paper is explicit about that.
