"""Thin object interface for 2D atom-array geometries."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import networkx as nx
from jax import Array

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from quantum_control_grapes.plotting import plot_lattice

from quantum_control_grapes.basis import reduced_to_full_state
from quantum_control_grapes.lattice import (
    coords_to_networkx_graph,
    edges_by_distance as lattice_edges_by_distance,
    lattice_coords_2d,
    ring as ring_coords,
)
from quantum_control_grapes.symmetries import (
    build_trivial_orbit_basis,
    graph_automorphisms,
)

TrivialOrbitBasis = tuple[Array, Array, Array, Array, Array]


@dataclass(frozen=True)
class AtomArray2D:
    """A thin convenience wrapper around existing 2D lattice functions.

    This class is setup code and is not intended to be used inside ``jax.jit``.
    """

    coords: Array

    def __post_init__(self) -> None:
        coords = jnp.asarray(self.coords)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(
                f"coords must have shape (n_sites, 2), got {coords.shape}."
            )
        object.__setattr__(self, "coords", coords)

    @property
    def n_sites(self) -> int:
        """Number of sites in the atom array."""
        return int(self.coords.shape[0])

    @property
    def hilbert_space_size(self) -> int:
        """Size of the full computational Hilbert space."""
        return 2**self.n_sites

    @property
    def nn_distance(self) -> float:
        """Nearest-neighbor distance of the atom array."""
        distances = jnp.linalg.norm(
            self.coords[:, None, :] - self.coords[None, :, :],
            axis=-1,
        )

        # Ignore the zero diagonal distances by replacing them with infinity.
        distances = jnp.where(
            distances > 0.0,
            distances,
            jnp.inf,
        )

        return float(jnp.min(distances))

    @classmethod
    def from_coords(cls, coords: Array) -> AtomArray2D:
        """Create an atom array from explicit coordinates."""
        return cls(coords=coords)

    @classmethod
    def from_bravais(
        cls,
        a1: Array,
        a2: Array,
        basis: Array,
        l1: int,
        l2: int,
    ) -> AtomArray2D:
        """Create an atom array from a 2D Bravais lattice with a basis."""
        return cls(coords=lattice_coords_2d(a1, a2, basis, l1, l2))

    @classmethod
    def square(
        cls,
        l1: int,
        l2: int,
        spacing: float = 1.0,
        basis: Array | None = None,
    ) -> AtomArray2D:
        """Create a square atom array."""
        basis = jnp.array([[0.0, 0.0]]) if basis is None else basis
        a1 = spacing * jnp.array([0.0, 1.0])
        a2 = spacing * jnp.array([1.0, 0.0])
        return cls.from_bravais(a1, a2, basis, l1, l2)

    @classmethod
    def triangular(
        cls,
        l1: int,
        l2: int,
        spacing: float = 1.0,
        basis: Array | None = None,
    ) -> AtomArray2D:
        """Create a triangular atom array."""
        basis = jnp.array([[0.0, 0.0]]) if basis is None else basis
        a1 = spacing * jnp.array([jnp.cos(jnp.pi / 3), jnp.sin(jnp.pi / 3)])
        a2 = spacing * jnp.array([1.0, 0.0])
        return cls.from_bravais(a1, a2, basis, l1, l2)

    @classmethod
    def ring(cls, n_sites: int, nn_distance: float = 1.0) -> AtomArray2D:
        """
        Creates a ring geometry atom array
        n_sites: number of sites or atoms
        nn_distance: Nearest neighbor distance in micrometers
        """
        return cls.from_coords(ring_coords(n_sites, nn_distance))

    def edges_by_distance(
        self, neigh: int = 1, tol: float = 1e-3
    ) -> tuple[Array, Array]:
        """Return undirected edges selected by distance shell."""
        return lattice_edges_by_distance(self.coords, neigh=neigh, tol=tol)

    def to_networkx_graph(self, neigh: int = 1, tol: float = 1e-3) -> nx.Graph:
        """Build a NetworkX graph from the atom-array coordinates."""
        return coords_to_networkx_graph(self.coords, neigh=neigh, tol=tol)

    def automorphisms(self, neigh: int = 1, tol: float = 1e-3) -> Array:
        """Return graph automorphisms for the distance-selected graph."""
        return graph_automorphisms(self.to_networkx_graph(neigh=neigh, tol=tol))

    def trivial_orbit_basis(
        self, neigh: int = 1, tol: float = 1e-3
    ) -> TrivialOrbitBasis:
        """Build the trivial symmetry-sector orbit basis."""
        return build_trivial_orbit_basis(
            self.automorphisms(neigh=neigh, tol=tol),
            self.n_sites,
        )

    def project_reduced_to_full(
        self,
        reduced_state: Array,
        orbit_basis: TrivialOrbitBasis | None = None,
        neigh: int = 1,
        tol: float = 1e-3,
    ) -> Array:
        """Expand a reduced orbit-basis state into the full Hilbert space."""
        if orbit_basis is None:
            orbit_basis = self.trivial_orbit_basis(neigh=neigh, tol=tol)

        heads, head_of_x, orbit_size_by_head, _, _ = orbit_basis
        return reduced_to_full_state(
            reduced_state,
            heads,
            head_of_x,
            orbit_size_by_head,
        )

    def plot(
        self,
        sites_a: Array | None = None,
        ax: Axes | None = None,
        show: bool = True,
    ) -> tuple[Figure, Axes]:
        """Plot the atom array, optionally highlighting a subset of sites.

        Parameters
        ----------
         sites_a:
        Optional site indices to highlight, for example one side of a
        bipartition.
        ax:
        Optional Matplotlib axis. If ``None``, a new figure and axis are created.
        show:
        Whether to call ``plt.show()``.

        Returns
        -------
        fig, ax:
        Matplotlib figure and axis containing the plot.
        """
        return plot_lattice(self.coords, sites_a=sites_a, ax=ax, show=show)

    def reduced_hilbert_space_size(
        self,
        neigh: int = 1,
        tol: float = 1e-3,
    ) -> int:
        """Size of the trivial symmetry-reduced Hilbert space."""
        heads, *_ = self.trivial_orbit_basis(neigh=neigh, tol=tol)
        return int(heads.shape[0])
