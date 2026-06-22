"""Objective functions and state diagnostics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from quantum_control_grapes.basis import reduced_to_full_state, schmidt_matrix


def entropy(probabilities: Array) -> Array:
    """Return the natural-log Shannon/von Neumann entropy."""
    return -jnp.sum(probabilities * jnp.log(probabilities + 1e-20))


def entanglement_spectrum(
    psi_full: Array, n_sites: int, a_sites: tuple[int, ...]
) -> Array:
    """Return normalized Schmidt weights sorted in descending order."""
    psi_matrix = schmidt_matrix(psi_full, n_sites, a_sites)
    singular_values = jnp.linalg.svd(psi_matrix, compute_uv=False)
    weights = (singular_values**2).real
    weights = weights / jnp.sum(weights)
    return jnp.sort(weights, descending=True)


def entropy_from_full_state(
    psi_full: Array, n_sites: int, a_sites: tuple[int, ...]
) -> Array:
    """Return the entanglement entropy of a subsystem."""
    return entropy(entanglement_spectrum(psi_full, n_sites, a_sites))


def entropy_half(psi: Array, dim_a: int, dim_b: int) -> Array:
    """Return entropy from a direct ``(dim_a, dim_b)`` bipartition."""
    schmidt = psi.reshape((dim_a, dim_b))
    singular_values = jnp.linalg.svd(schmidt, full_matrices=False, compute_uv=False)
    weights = singular_values * singular_values
    return -jnp.sum(weights * jnp.where(weights != 0, jnp.log(weights), 0.0))


def entropy_from_reduced_state(
    reduced_state: Array,
    heads: Array,
    head_of_x: Array,
    orbit_size_by_head: Array,
    n_sites: int,
    a_sites: tuple[int, ...],
) -> Array:
    """Expand a reduced state and return its subsystem entropy."""
    psi_full = reduced_to_full_state(
        reduced_state, heads, head_of_x, orbit_size_by_head
    )
    return entropy_from_full_state(psi_full, n_sites, a_sites)


def entanglement_spectrum_from_reduced_state(
    reduced_state: Array,
    heads: Array,
    head_of_x: Array,
    orbit_size_by_head: Array,
    n_sites: int,
    a_sites: tuple[int, ...],
) -> Array:
    """Expand a reduced state and return its entanglement spectrum."""
    psi_full = reduced_to_full_state(
        reduced_state, heads, head_of_x, orbit_size_by_head
    )
    return entanglement_spectrum(psi_full, n_sites, a_sites)


@jax.jit
def log_infidelity(target: Array, actual: Array) -> Array:
    """Return ``-log(|<target|actual>|**2)``."""
    return -jnp.log(jnp.abs(jnp.vdot(target, actual)) ** 2)


def ratio_spacing_normal(values: Array) -> Array:
    """Return adjacent-gap ratios for a sorted one-dimensional spectrum."""
    gaps = jnp.diff(values)
    d1 = gaps[:-1]
    d2 = gaps[1:]
    return jnp.minimum(d1, d2) / jnp.maximum(d1, d2)
