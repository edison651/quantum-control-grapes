"""State diagnostics and spectral statistics."""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax import Array


def entropy(probabilities: Array) -> Array:
    """Return the natural-log Shannon/von Neumann entropy."""
    return -jnp.sum(probabilities * jnp.log(probabilities + 1e-20))


def schmidt_matrix(
    psi_full: Array,
    n_sites: int,
    a_sites: Sequence[int],
) -> Array:
    """Return the Schmidt matrix for a bipartition A | B.

    Parameters
    ----------
    psi_full:
        Full Hilbert-space state with shape ``(2**n_sites,)``.
    n_sites:
        Number of qubits/spins.
    a_sites:
        Sites belonging to subsystem A.
    """
    psi_full = psi_full / jnp.linalg.norm(psi_full)

    a_sites = tuple(int(site) for site in a_sites)
    b_sites = tuple(site for site in range(n_sites) if site not in a_sites)

    order = a_sites + b_sites

    # Site i corresponds to bit i. In the tensor representation, bit i maps to
    # axis n_sites - 1 - i.
    perm_axes = tuple(n_sites - 1 - site for site in order)

    n_a = len(a_sites)
    n_b = n_sites - n_a

    psi_tensor = psi_full.reshape((2,) * n_sites)
    psi_perm = jnp.transpose(psi_tensor, axes=perm_axes)

    return psi_perm.reshape((1 << n_a, 1 << n_b))


def entanglement_spectrum(
    psi_full: Array,
    n_sites: int,
    a_sites: Sequence[int],
) -> Array:
    """Return normalized Schmidt weights sorted in descending order."""
    psi_matrix = schmidt_matrix(psi_full, n_sites, a_sites)

    singular_values = jnp.linalg.svd(psi_matrix, compute_uv=False)
    weights = (singular_values**2).real
    weights = weights / jnp.sum(weights)

    return jnp.sort(weights, descending=True)


def entropy_from_full_state(
    psi_full: Array,
    n_sites: int,
    a_sites: Sequence[int],
) -> Array:
    """Return the entanglement entropy of subsystem A."""
    return entropy(entanglement_spectrum(psi_full, n_sites, a_sites))


def entropy_half(
    psi: Array,
    dim_a: int,
    dim_b: int,
) -> Array:
    """Return entropy from a direct ``(dim_a, dim_b)`` bipartition."""
    schmidt = psi.reshape((dim_a, dim_b))
    singular_values = jnp.linalg.svd(
        schmidt,
        full_matrices=False,
        compute_uv=False,
    )
    weights = singular_values * singular_values

    return -jnp.sum(weights * jnp.where(weights != 0, jnp.log(weights), 0.0))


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
