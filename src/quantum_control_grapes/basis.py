"""Basis transformations and bipartitions for quantum states."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array
from collections.abc import Sequence


@dataclass(frozen=True)
class TrivialOrbitBasis:
    """Trivial symmetry-sector orbit basis data."""

    heads: Array
    head_of_x: Array
    orbit_size_by_head: Array
    sizes: Array
    denom: Array
    n_sites: int

    @property
    def size(self) -> int:
        """Number of trivial-sector orbit-basis states."""
        return int(self.heads.shape[0])

    @property
    def full_size(self) -> int:
        """Number of full computational-basis states."""
        return int(self.head_of_x.shape[0])

    def project_reduced_to_full(self, reduced_state: Array) -> Array:
        """Expand a trivial-sector orbit-basis state into the full basis."""
        return reduced_to_full_state(
            reduced_state,
            self.heads,
            self.head_of_x,
            self.orbit_size_by_head,
        )

    def entanglement_entropy(
        self,
        reduced_state: Array,
        a_sites: Sequence[int],
    ) -> Array:
        """Return bipartite entanglement entropy from a reduced state."""
        from quantum_control_grapes.diagnostics import entropy_from_full_state

        full_state = self.project_reduced_to_full(reduced_state.squeeze(-1))
        return entropy_from_full_state(
            psi_full=full_state,
            n_sites=self.n_sites,
            a_sites=a_sites,
        )

    def entanglement_spectrum(
        self,
        reduced_state: Array,
        a_sites: Sequence[int],
    ) -> Array:
        """Return the bipartite entanglement spectrum from a reduced state."""
        from quantum_control_grapes.diagnostics import entanglement_spectrum

        full_state = self.project_reduced_to_full(reduced_state.squeeze(-1))
        return entanglement_spectrum(
            psi_full=full_state,
            n_sites=self.n_sites,
            a_sites=a_sites,
        )


def reduced_to_full_state(
    reduced_state: Array,
    heads: Array,
    head_of_x: Array,
    orbit_size_by_head: Array,
) -> Array:
    """Expand a trivial-sector orbit-basis state into the full basis."""
    full_basis_size = head_of_x.shape[0]
    head_to_index = -jnp.ones((full_basis_size,), dtype=jnp.int32)
    head_to_index = head_to_index.at[heads].set(
        jnp.arange(heads.shape[0], dtype=jnp.int32)
    )

    reduced_indices = head_to_index[head_of_x]
    orbit_sizes = orbit_size_by_head[head_of_x].astype(jnp.float32)
    return reduced_state[reduced_indices] / jnp.sqrt(orbit_sizes)


def full_born_probabilities(basis: TrivialOrbitBasis, rho: Array) -> Array:
    """Return computational-basis Born probabilities from a reduced density matrix.

    A trivial-sector orbit state is the uniform superposition over its orbit,
    so for a density matrix supported on that sector

        p(x) = rho_red[a(x), a(x)] / |O_a(x)|,

    where ``a(x)`` is the orbit of bitstring ``x`` and ``|O_a(x)|`` its size.
    The result is only valid for states in the trivial symmetry sector.

    Parameters
    ----------
    basis:
        Trivial orbit basis in which ``rho`` is written.
    rho:
        Reduced density matrix with shape ``(..., basis.size, basis.size)``.
        Leading batch dimensions (e.g. pulses or times) are kept.

    Returns
    -------
    probabilities:
        Real array with shape ``(..., 2**n_sites)``. Entry ``x`` is the
        probability of bitstring ``x`` (site ``i`` = bit ``i``). The real
        dtype matching ``rho`` is preserved.
    """
    head_to_index = -jnp.ones((basis.full_size,), dtype=jnp.int32)
    head_to_index = head_to_index.at[basis.heads].set(
        jnp.arange(basis.size, dtype=jnp.int32)
    )

    reduced_index = head_to_index[basis.head_of_x]
    reduced_probabilities = jnp.real(jnp.diagonal(rho, axis1=-2, axis2=-1))
    orbit_size = basis.orbit_size_by_head[basis.head_of_x].astype(
        reduced_probabilities.dtype
    )
    return reduced_probabilities[..., reduced_index] / orbit_size


def schmidt_matrix(psi_full: Array, n_sites: int, a_sites: tuple[int, ...]) -> Array:
    """Return the Schmidt matrix for a selected subsystem.

    Site ``i`` corresponds to bit ``i`` in the computational-basis integer.
    The axis reversal below preserves that little-endian site convention.
    """
    psi_full = psi_full / jnp.linalg.norm(psi_full)

    a_sites = tuple(int(site) for site in a_sites)
    b_sites = tuple(site for site in range(n_sites) if site not in a_sites)

    order = a_sites + b_sites
    permuted_axes = tuple(n_sites - 1 - site for site in order)

    n_a = len(a_sites)
    n_b = n_sites - n_a

    psi_tensor = psi_full.reshape((2,) * n_sites)
    psi_permuted = jnp.transpose(psi_tensor, axes=permuted_axes)
    return psi_permuted.reshape((1 << n_a, 1 << n_b))


def random_normalized_state(key: Array, dimension: int) -> Array:
    """Generate a normalized complex random state."""
    import jax

    key_re, key_im = jax.random.split(key)
    re = jax.random.normal(key_re, (dimension,)) / jnp.sqrt(2.0)
    im = jax.random.normal(key_im, (dimension,)) / jnp.sqrt(2.0)
    state = re + 1j * im
    return state / jnp.linalg.norm(state)
