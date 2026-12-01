"""Utilities for constructing lattice geometries."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array
import networkx as nx
import numpy as np


def lattice_coords_2d(
    a1: Array,
    a2: Array,
    basis: Array,
    l1: int,
    l2: int,
    dtype=None,
) -> Array:
    """Construct coordinates for a 2D Bravais lattice with a basis.

    The lattice sites are

        r(n1, n2, alpha) = n1 * a1 + n2 * a2 + basis[alpha],

    where ``n1 = 0, ..., l1 - 1``, ``n2 = 0, ..., l2 - 1``, and
    ``alpha = 0, ..., B - 1``.

    The flattened site index is

        i = ((n1 * l2 + n2) * B + alpha).

    Parameters
    ----------
    a1:
        First primitive lattice vector with shape ``(2,)``.
    a2:
        Second primitive lattice vector with shape ``(2,)``.
    basis:
        Basis offsets inside the unit cell with shape ``(B, 2)``.
    l1:
        Number of unit cells along the ``a1`` direction.
    l2:
        Number of unit cells along the ``a2`` direction.
    dtype:
        Floating-point dtype used for the returned coordinates.

    Returns
    -------
    coords:
        Lattice coordinates with shape ``(l1 * l2 * B, 2)``.
    """
    if l1 <= 0 or l2 <= 0:
        raise ValueError("l1 and l2 must be positive integers.")

    a1 = jnp.asarray(a1)
    a2 = jnp.asarray(a2)
    basis = jnp.asarray(basis)

    if dtype is not None:
        a1 = a1.astype(dtype)
        a2 = a2.astype(dtype)
        basis = basis.astype(dtype)

    if a1.shape != (2,):
        raise ValueError(f"a1 must have shape (2,), got {a1.shape}.")
    if a2.shape != (2,):
        raise ValueError(f"a2 must have shape (2,), got {a2.shape}.")
    if basis.ndim != 2 or basis.shape[1] != 2:
        raise ValueError(f"basis must have shape (B, 2), got {basis.shape}.")

    n_basis = basis.shape[0]

    n1 = jnp.repeat(jnp.arange(l1, dtype=dtype), l2)
    n2 = jnp.tile(jnp.arange(l2, dtype=dtype), l1)

    cell_origins = n1[:, None] * a1[None, :] + n2[:, None] * a2[None, :]

    coords = (cell_origins[:, None, :] + basis[None, :, :]).reshape(
        l1 * l2 * n_basis,
        2,
    )
    return coords


def edges_by_distance(
    coords: Array,
    neigh: int = 1,
    tol: float = 1e-3,
    dtype=None,
) -> tuple[Array, Array]:
    """Return undirected edges selected by distance shell.

    The function returns all pairs ``(u, v)`` with ``u < v`` such that

        |r_uv - r_target| <= tol,

    where ``r_target`` is selected from the sorted distances between site 0
    and all other sites. With the current convention, ``neigh=1`` corresponds
    to the nearest-neighbor distance from site 0.

    Parameters
    ----------
    coords:
        Site coordinates with shape ``(n_sites, dim)``.
    neigh:
        Neighbor-shell index in the sorted distance list from site 0.
        The value ``neigh=1`` selects the first nonzero distance.
    tol:
        Absolute distance tolerance.
    dtype:
        Optional dtype used internally. If ``None``, the dtype of ``coords`` is
        preserved.

    Returns
    -------
    u, v:
        Integer arrays defining undirected edges ``(u[k], v[k])`` with
        ``u[k] < v[k]``.
    """
    coords = jnp.asarray(coords)
    if dtype is not None:
        coords = coords.astype(dtype)

    if coords.ndim != 2:
        raise ValueError(f"coords must have shape (n_sites, dim), got {coords.shape}.")
    if neigh <= 0:
        raise ValueError("neigh must be positive. Use neigh=1 for nearest neighbors.")
    if tol <= 0:
        raise ValueError("tol must be positive.")

    n_sites = coords.shape[0]

    displacements = coords[:, None, :] - coords[None, :, :]
    distances = jnp.linalg.norm(displacements, axis=-1)

    upper_mask = jnp.triu(jnp.ones((n_sites, n_sites), dtype=bool), k=1)

    r_target = jnp.sort(distances[0, :])[neigh]

    edge_mask = upper_mask & (jnp.abs(distances - r_target) <= tol)

    u, v = jnp.where(edge_mask)

    return u.astype(jnp.int32), v.astype(jnp.int32)


def coords_to_networkx_graph(
    coords: Array,
    neigh: int = 1,
    tol: float = 1e-3,
) -> nx.Graph:
    """Build a NetworkX graph from lattice coordinates.

    Nodes are labeled by integer site indices. Each node has a ``"pos"``
    attribute storing its 2D position as ``(x, y)``. Edges are selected by
    distance shell using :func:`edges_by_distance`.

    Parameters
    ----------
    coords:
        Site coordinates with shape ``(n_sites, 2)``.
    neigh:
        Neighbor-shell index passed to ``edges_by_distance``.
    tol:
        Distance tolerance passed to ``edges_by_distance``.

    Returns
    -------
    graph:
        Undirected NetworkX graph with node positions and distance-selected edges.
    """
    # Convert coordinates to a NumPy array because NetworkX is not a JAX library.
    coords_np = np.asarray(coords)

    # Check that the input has the expected 2D coordinate shape.
    if coords_np.ndim != 2 or coords_np.shape[1] != 2:
        raise ValueError(f"coords must have shape (n_sites, 2), got {coords_np.shape}.")

    # Number of lattice sites.
    n_sites = coords_np.shape[0]

    # Compute the selected graph edges using the JAX distance-based function.
    u, v = edges_by_distance(coords, neigh=neigh, tol=tol)

    # Convert JAX arrays to ordinary Python integer pairs.
    edges = list(zip(map(int, u), map(int, v)))

    # Create an empty undirected graph.
    graph = nx.Graph()

    # Add one node per lattice site.
    graph.add_nodes_from(range(n_sites))

    # Store the 2D position of each site as a NetworkX node attribute.
    positions = {
        i: (float(coords_np[i, 0]), float(coords_np[i, 1])) for i in range(n_sites)
    }
    nx.set_node_attributes(graph, positions, "pos")

    # Add the distance-selected undirected edges.
    graph.add_edges_from(edges)

    return graph


def ring(n_sites: int, nn_distance: float = 1.0) -> Array:
    """Generate coordinates for a regular ring.

    The nearest-neighbor distance is ``nn_distance``. The first site lies on
    the positive y-axis, matching the convention in the original module.
    """
    if n_sites <= 2:
        raise ValueError("n_sites must be greater than 2 for a ring.")

    radius = nn_distance * 0.5 / jnp.sin(jnp.pi / n_sites)
    site_indices = jnp.arange(n_sites)
    x = radius * jnp.sin(2.0 * jnp.pi * site_indices / n_sites)
    y = radius * jnp.cos(2.0 * jnp.pi * site_indices / n_sites)
    return jnp.stack([x, y], axis=1)


def ready_to_use_lattices(
    atom_distance: float,
    geometry: str,
    lx: int | None = None,
    ly: int | None = None,
    n_sites: int | None = None,
) -> Array:
    """Construct common lattice geometries used by the GRAPE examples.

    This is setup code and is not intended to be used inside ``jax.jit``.
    """
    if geometry == "ring":
        if n_sites is None:
            raise ValueError("For geometry='ring', n_sites must be provided.")
        return ring(n_sites, atom_distance)

    if geometry in ("square", "triangular"):
        if lx is None or ly is None:
            raise ValueError(f"For geometry={geometry!r}, lx and ly must be provided.")

        angle = jnp.pi / 2 if geometry == "square" else jnp.pi / 3

        a1 = atom_distance * np.array([1, 0])
        a2 = atom_distance * np.array([jnp.cos(angle), jnp.sin(angle)])
        basis = np.array([[0, 0]])

        # Preserve the original module's primitive-vector ordering.
        return lattice_coords_2d(a2, a1, basis, int(lx), int(ly))

    raise ValueError(f"Unknown geometry: {geometry}")
