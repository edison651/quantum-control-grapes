"""Graph symmetries and symmetry-reduced computational bases."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import networkx as nx
from jax import Array


def graph_automorphisms(graph: nx.Graph) -> Array:
    """Return all graph automorphisms as site permutations.

    The output array has shape ``(n_symmetries, n_sites)``. Each row is a
    permutation ``p`` with convention

        p[i] = new position of site i.

    Parameters
    ----------
    graph:
        NetworkX graph whose nodes are assumed to be labeled ``0, ..., n_sites - 1``.

    Returns
    -------
    permutations:
        Integer array of graph automorphisms with shape ``(n_symmetries, n_sites)``.
    """
    n_sites = graph.number_of_nodes()

    expected_nodes = set(range(n_sites))
    if set(graph.nodes) != expected_nodes:
        raise ValueError(
            "Graph nodes must be labeled consecutively from 0 to n_sites - 1."
        )

    matcher = nx.algorithms.isomorphism.GraphMatcher(graph, graph)

    automorphisms = list(matcher.isomorphisms_iter())

    permutations = jnp.array(
        [[mapping[i] for i in range(n_sites)] for mapping in automorphisms],
        dtype=jnp.int32,
    )

    return permutations


def apply_permutation_to_int(
    x: Array,
    permutation: Array,
    n_sites: int,
) -> Array:
    """Apply a site permutation to a computational-basis integer.

    The integer ``x`` represents a bitstring. Site ``i`` corresponds to bit ``i``.
    The permutation convention is

        permutation[i] = new position of bit originally at site i.

    Parameters
    ----------
    x:
        Computational-basis state encoded as an unsigned integer.
    permutation:
        Site permutation with shape ``(n_sites,)``.
    n_sites:
        Number of sites.

    Returns
    -------
    y:
        Permuted computational-basis state encoded as ``uint32``.
    """
    if n_sites <= 0:
        raise ValueError("n_sites must be positive.")
    if n_sites > 32:
        raise ValueError(
            "This function uses uint32 and therefore requires n_sites <= 32."
        )

    permutation = jnp.asarray(permutation, dtype=jnp.int32)

    if permutation.shape != (n_sites,):
        raise ValueError(
            f"permutation must have shape ({n_sites},), got {permutation.shape}."
        )

    x = jnp.asarray(x, dtype=jnp.uint32)

    bit_positions = jnp.arange(n_sites, dtype=jnp.uint32)
    # Shift the integer x to the right by 0, 1, ..., n_sites - 1 positions.
    # After each shift, the bit originally at that site is moved to the
    # least-significant position. The bitwise AND with 1 then extracts it.
    bits = (x >> bit_positions) & jnp.uint32(1)

    permuted_bits = jnp.zeros((n_sites,), dtype=jnp.uint32).at[permutation].set(bits)

    y = jnp.sum(permuted_bits << bit_positions)

    return y.astype(jnp.uint32)


def canonical_representative(
    x: Array,
    permutations: Array,
    n_sites: int,
) -> Array:
    """Return the canonical representative of the symmetry orbit of ``x``.

    The canonical representative is chosen as the smallest integer obtained by
    applying all permutations to ``x``.

    Parameters
    ----------
    x:
        Computational-basis state encoded as an unsigned integer.
    permutations:
        Site permutations with shape ``(n_symmetries, n_sites)``.
    n_sites:
        Number of sites.

    Returns
    -------
    representative:
        Smallest integer in the symmetry orbit of ``x``.
    """
    permutations = jnp.asarray(permutations, dtype=jnp.int32)

    if permutations.ndim != 2 or permutations.shape[1] != n_sites:
        raise ValueError(
            f"permutations must have shape (n_symmetries, {n_sites}), "
            f"got {permutations.shape}."
        )

    images = jax.vmap(
        lambda permutation: apply_permutation_to_int(x, permutation, n_sites)
    )(permutations)

    return jnp.min(images)


def build_trivial_orbit_basis(
    permutations: Array,
    n_sites: int,
) -> tuple[Array, Array, Array, Array, Array]:
    """Build the orbit basis for the trivial symmetry sector.

    Computational-basis states related by graph automorphisms are grouped into
    symmetry orbits. Each orbit is represented by its canonical head, chosen as
    the smallest integer in the orbit.

    Parameters
    ----------
    permutations:
        Site permutations with shape ``(n_symmetries, n_sites)``.
    n_sites:
        Number of sites.

    Returns
    -------
    heads:
        Canonical orbit representatives with shape ``(n_orbits,)``.
    head_of_x:
        Array with shape ``(2**n_sites,)`` mapping each computational-basis
        integer ``x`` to its canonical representative.
    orbit_size_by_head:
        Array with shape ``(2**n_sites,)``. Nonzero entries give the orbit size
        for each canonical representative.
    sizes_heads:
        Orbit sizes aligned with ``heads``.
    denom:
        Matrix with entries ``sqrt(|O_a| |O_b|)`` and shape
        ``(n_orbits, n_orbits)``.
    """
    if n_sites <= 0:
        raise ValueError("n_sites must be positive.")
    if n_sites > 32:
        raise ValueError(
            "This function uses uint32 and therefore requires n_sites <= 32."
        )

    permutations = jnp.asarray(permutations, dtype=jnp.int32)

    if permutations.ndim != 2 or permutations.shape[1] != n_sites:
        raise ValueError(
            f"permutations must have shape (n_symmetries, {n_sites}), "
            f"got {permutations.shape}."
        )

    n_full_basis = 1 << n_sites

    basis_states = jnp.arange(n_full_basis, dtype=jnp.uint32)

    head_of_x = jax.vmap(lambda x: canonical_representative(x, permutations, n_sites))(
        basis_states
    )

    orbit_size_by_head = jnp.bincount(
        head_of_x,
        length=n_full_basis,
    ).astype(jnp.int32)

    is_head = (orbit_size_by_head > 0) & (head_of_x == basis_states)

    heads = basis_states[is_head]

    sizes_heads = orbit_size_by_head[heads].astype(jnp.float32)

    denom = jnp.sqrt(sizes_heads[:, None] * sizes_heads[None, :])

    return heads, head_of_x, orbit_size_by_head, sizes_heads, denom
