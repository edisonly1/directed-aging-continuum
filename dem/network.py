"""
network.py
==========
Generate a 2D disordered central-force spring network near (just above) the
isostatic point.

Model / boundary conditions
---------------------------
- Boundary conditions: PERIODIC (the box is a torus of size L x L). This is the
  cleanest choice for measuring bulk/shear moduli via affine strains, because
  there is no surface layer. Bonds connect nodes across the periodic images;
  each bond stores the integer image shift so the minimum-image convention is
  applied consistently in mechanics.py.

- Topology: random points (perturbed triangular lattice by default, or uniform
  random), Delaunay triangulation gives a dense set of candidate bonds, then we
  randomly prune bonds to tune the mean coordination number z to a target value
  just above the 2D central-force isostatic point z_c = 4 (Maxwell counting).

- Each bond i has: endpoints (a, b), an integer periodic image shift (sx, sy),
  a spring constant k_i (default 1.0), and a rest length L0_i set equal to the
  current geometric length so the as-generated network is unstressed.

Maxwell / isostatic counting (2D, central forces, periodic)
-----------------------------------------------------------
    z_c = 2 * d = 4   (d = 2)
We tune z = 2 * N_bonds / N_nodes to z_c + dz with small dz > 0 so the network
is rigid but only marginally so (the regime where aging/relaxation is most
interesting; Goodrich-Liu-Nagel PRL 114, 225501 (2015)).

All randomness is driven by a caller-supplied integer seed (np.random.default_rng).
No time-based randomness anywhere.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay


class SpringNetwork:
    """Container for a periodic 2D central-force spring network.

    Attributes
    ----------
    L : float
        Box edge length (square periodic box [0, L) x [0, L)).
    pos : (N, 2) float array
        Node reference positions (in [0, L)).
    bonds : (M, 2) int array
        Node-index pairs (a, b) for each bond.
    shifts : (M, 2) int array
        Periodic image shift for endpoint b relative to a, in units of L.
        The bond vector is pos[b] + shifts*L - pos[a].
    k : (M,) float array
        Spring constants.
    L0 : (M,) float array
        Rest lengths.
    """

    def __init__(self, L, pos, bonds, shifts, k, L0):
        self.L = float(L)
        self.pos = np.asarray(pos, dtype=float)
        self.bonds = np.asarray(bonds, dtype=int)
        self.shifts = np.asarray(shifts, dtype=int)
        self.k = np.asarray(k, dtype=float)
        self.L0 = np.asarray(L0, dtype=float)

    @property
    def n_nodes(self):
        return self.pos.shape[0]

    @property
    def n_bonds(self):
        return self.bonds.shape[0]

    @property
    def z(self):
        """Mean coordination number z = 2 M / N."""
        return 2.0 * self.n_bonds / self.n_nodes

    def bond_vectors(self, pos=None):
        """Minimum-image bond vectors (M, 2) for given (or reference) positions.

        Uses the stored integer image shifts so the connectivity is preserved
        even under large affine deformation (the shift is a topological label,
        not recomputed each call)."""
        if pos is None:
            pos = self.pos
        a = self.bonds[:, 0]
        b = self.bonds[:, 1]
        return pos[b] + self.shifts * self.L - pos[a]

    def bond_lengths(self, pos=None):
        return np.linalg.norm(self.bond_vectors(pos), axis=1)

    def copy(self):
        return SpringNetwork(
            self.L, self.pos.copy(), self.bonds.copy(),
            self.shifts.copy(), self.k.copy(), self.L0.copy(),
        )


def _periodic_delaunay_bonds(pos, L):
    """Build a candidate bond list under periodic BCs.

    Strategy: tile the point set into the 3x3 block of periodic images, run a
    single Delaunay triangulation on the tiled set, then map every edge back to
    the central cell. Each unique (a, b) edge is recorded once together with the
    integer image shift of b relative to a. This recovers bonds that wrap around
    the box without double counting.
    """
    n = pos.shape[0]
    shifts_grid = np.array([(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    tiled = np.vstack([pos + s * L for s in shifts_grid])
    # owner[k] = original node index of tiled point k; img[k] = its image shift
    owner = np.tile(np.arange(n), len(shifts_grid))
    img = np.repeat(shifts_grid, n, axis=0)

    tri = Delaunay(tiled)
    edges = set()
    # collect all triangle edges
    simplices = tri.simplices
    pairs = [(0, 1), (1, 2), (0, 2)]
    seen = {}
    bonds = []
    shifts = []
    for s in simplices:
        for (ii, jj) in pairs:
            p, q = s[ii], s[jj]
            op, oq = owner[p], owner[q]
            # keep an edge only if at least one endpoint is in the central cell
            cp = np.all(img[p] == 0)
            cq = np.all(img[q] == 0)
            if not (cp or cq):
                continue
            # normalize so the central-cell node is the anchor 'a'
            if cp:
                a, b = op, oq
                shift = img[q] - img[p]
            else:
                a, b = oq, op
                shift = img[p] - img[q]
            if a == b and np.all(shift == 0):
                continue  # self loop
            # canonical key independent of orientation
            if a < b:
                key = (a, b, int(shift[0]), int(shift[1]))
            else:
                key = (b, a, int(-shift[0]), int(-shift[1]))
            if key in seen:
                continue
            seen[key] = True
            bonds.append((key[0], key[1]))
            shifts.append((key[2], key[3]))
    return np.array(bonds, dtype=int), np.array(shifts, dtype=int)


def generate_network(n_nodes=120, z_target=4.4, seed=0, lattice="triangular",
                     jitter=0.18, k=1.0):
    """Generate a periodic disordered spring network with mean z near z_target.

    Parameters
    ----------
    n_nodes : int
        Number of nodes. With z ~ 4 this gives ~ 2*n_nodes bonds; e.g.
        n_nodes=120 -> ~250 bonds (tiny quick test), n_nodes ~ 500-1000 for
        production (~1000-2000 bonds).
    z_target : float
        Desired mean coordination (just above z_c = 4). Bonds are pruned at
        random until z <= z_target.
    seed : int
        RNG seed (required; deterministic output).
    lattice : {"triangular", "random"}
        Initial point pattern. "triangular" + jitter gives a well-connected
        Delaunay graph close to z=6 before pruning; "random" is more disordered.
    jitter : float
        Fractional random displacement of triangular lattice points.
    k : float
        Initial uniform spring constant.

    Returns
    -------
    SpringNetwork
    """
    rng = np.random.default_rng(seed)

    if lattice == "triangular":
        # near-square count: choose nx, ny so nx*ny ~ n_nodes, with triangular
        # offset rows. Box size L chosen so spacing ~ 1.
        ny = int(round(np.sqrt(n_nodes)))
        nx = int(round(n_nodes / ny))
        n_nodes = nx * ny
        ax, ay = 1.0, np.sqrt(3.0) / 2.0  # triangular row spacing
        L = nx * ax  # square-ish box; we force a square box of edge L
        # build points; second axis scaled to also span L for a square torus
        xs = (np.arange(nx) + 0.0)[None, :] * ax
        xs = np.repeat(xs, ny, axis=0)
        row_offset = (np.arange(ny) % 2)[:, None] * 0.5 * ax
        xs = (xs + row_offset).ravel()
        ys = (np.arange(ny)[:, None] * ay)
        ys = np.repeat(ys, nx, axis=1).ravel()
        # rescale y to fill a square box of edge L (keeps PBC square)
        ys = ys / (ny * ay) * L
        pos = np.column_stack([xs % L, ys % L])
        pos += jitter * rng.standard_normal(pos.shape)
        pos %= L
    elif lattice == "random":
        L = np.sqrt(n_nodes)  # density ~ 1 point per unit area
        pos = rng.uniform(0.0, L, size=(n_nodes, 2))
    else:
        raise ValueError(f"unknown lattice {lattice!r}")

    bonds, shifts = _periodic_delaunay_bonds(pos, L)

    # Prune at random down to z_target.
    n = pos.shape[0]
    target_m = int(round(z_target * n / 2.0))
    m = bonds.shape[0]
    if target_m < m:
        keep = rng.permutation(m)[:target_m]
        keep.sort()
        bonds = bonds[keep]
        shifts = shifts[keep]

    net = SpringNetwork(
        L=L, pos=pos, bonds=bonds, shifts=shifts,
        k=np.full(bonds.shape[0], float(k)),
        L0=np.empty(bonds.shape[0]),
    )
    # rest lengths = current geometric lengths => unstressed reference state
    net.L0 = net.bond_lengths()
    return net


if __name__ == "__main__":
    net = generate_network(n_nodes=120, z_target=4.4, seed=1)
    print(f"nodes={net.n_nodes} bonds={net.n_bonds} z={net.z:.3f} L={net.L:.3f}")
