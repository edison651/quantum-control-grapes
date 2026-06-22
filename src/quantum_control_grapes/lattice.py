"""Utilities for constructing lattice geometries."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array


def lattice_coords_2d(
    a1: Array,
    a2: Array,
    basis: Array,
    l1: int,
    l2: int,
    dtype=jnp.float32,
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

    a1 = jnp.asarray(a1, dtype=dtype)
    a2 = jnp.asarray(a2, dtype=dtype)
    basis = jnp.asarray(basis, dtype=dtype)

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
