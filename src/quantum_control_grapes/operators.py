"""Operator actions and symmetry-reduced operator construction."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from quantum_control_grapes.basis import TrivialOrbitBasis
from dataclasses import dataclass


def single_site_action(
    basis_states: Array, site: int, operator: str
) -> tuple[Array, Array]:
    """Apply a single-site operator to computational-basis integers.

    The projector ``"n"`` preserves the original convention:
    ``n |0> = |0>`` and ``n |1> = 0``.
    """
    bit = ((basis_states >> jnp.uint32(site)) & jnp.uint32(1)).astype(jnp.float32)
    z_eigenvalue = (1.0 - 2.0 * bit).astype(jnp.float32)

    if operator == "I":
        ys = basis_states
        amplitude = jnp.ones(basis_states.shape, dtype=jnp.complex64)
    elif operator == "X":
        ys = basis_states ^ (jnp.uint32(1) << jnp.uint32(site))
        amplitude = jnp.ones(basis_states.shape, dtype=jnp.complex64)
    elif operator == "Y":
        ys = basis_states ^ (jnp.uint32(1) << jnp.uint32(site))
        amplitude = (1j * z_eigenvalue).astype(jnp.complex64)
    elif operator == "Z":
        ys = basis_states
        amplitude = z_eigenvalue.astype(jnp.complex64)
    elif operator == "n":
        ys = basis_states
        amplitude = (1.0 - bit).astype(jnp.complex64)
    else:
        raise ValueError(f"Unknown operator {operator!r}. Use I, X, Y, Z, or n.")

    return ys, amplitude


def reduce_operator_from_action(
    heads: Array,
    head_of_x: Array,
    denom: Array,
    ys: Array,
    amplitude: Array,
) -> Array:
    """Reduce a full-basis operator action into the trivial orbit basis."""
    full_basis_size = head_of_x.shape[0]
    reduced_size = heads.shape[0]

    head_to_index = -jnp.ones((full_basis_size,), dtype=jnp.int32)
    head_to_index = head_to_index.at[heads].set(
        jnp.arange(reduced_size, dtype=jnp.int32)
    )

    head_a = head_of_x
    head_b = head_of_x[ys]

    index_a = head_to_index[head_a]
    index_b = head_to_index[head_b]

    reduced = jnp.zeros((reduced_size, reduced_size), dtype=jnp.complex64)
    reduced = reduced.at[index_b, index_a].add(amplitude)

    return reduced / denom.astype(jnp.complex64)


def two_body_operator_action(
    basis_states: Array,
    site_i: int,
    operator_i: str,
    site_j: int,
    operator_j: str,
) -> tuple[Array, Array]:
    """Apply two single-site operators to computational-basis integers."""
    y1, amplitude1 = single_site_action(basis_states, site_i, operator_i)
    y2, amplitude2 = single_site_action(y1, site_j, operator_j)
    return y2, amplitude1 * amplitude2


def collective_operator(
    n_sites: int,
    operator: str,
    heads: Array,
    head_of_x: Array,
    denom: Array,
) -> Array:
    """Return the reduced collective operator ``sum_i O_i``."""

    def one_site(site: Array) -> Array:
        basis_states = jnp.arange(1 << n_sites, dtype=jnp.uint32)
        ys, amplitude = single_site_action(basis_states, site, operator)
        return reduce_operator_from_action(heads, head_of_x, denom, ys, amplitude)

    return jnp.sum(jax.vmap(one_site)(jnp.arange(n_sites)), axis=0)


def two_site_operator(
    site_i: int,
    operator_i: str,
    site_j: int,
    operator_j: str,
    heads: Array,
    head_of_x: Array,
    denom: Array,
    n_sites: int,
) -> Array:
    """Return a reduced two-site operator."""
    basis_states = jnp.arange(1 << n_sites, dtype=jnp.uint32)
    ys, amplitude = two_body_operator_action(
        basis_states, site_i, operator_i, site_j, operator_j
    )
    return reduce_operator_from_action(heads, head_of_x, denom, ys, amplitude)


@jax.jit
def expectation_value(operator_matrix: Array, states_t: Array) -> Array:
    """Return ``<psi|O|psi>`` for the shape convention used by the old module."""
    return jnp.real(
        jnp.einsum(
            "bij,bij->b",
            jnp.conjugate(states_t),
            operator_matrix @ states_t,
        )
    )


@jax.jit
def variance(operator_matrix: Array, states_t: Array) -> Array:
    """Return the operator variance for the old module's state shape convention."""
    operated = operator_matrix @ states_t
    return jnp.real(
        jnp.einsum("bij,bij->b", jnp.conjugate(operated), operated)
        - jnp.einsum("bij,bij->b", jnp.conjugate(states_t), operated) ** 2
    )


@dataclass(frozen=True)
class ReducedOperators:
    """Collective operators represented in the trivial orbit basis."""

    basis: TrivialOrbitBasis
    n_sites: int
    x: Array
    y: Array
    z: Array
    number: Array

    @property
    def dim(self) -> int:
        """Hilbert-space dimension of the reduced representation."""
        return int(self.x.shape[0])

    def as_dict(self) -> dict[str, Array]:
        """Return operators using the old-module naming convention."""
        return {
            "X": self.x,
            "Y": self.y,
            "Z": self.z,
            "n": self.number,
        }

    @classmethod
    def from_basis(
        cls,
        basis: TrivialOrbitBasis,
        n_sites: int,
    ) -> "ReducedOperators":
        """Construct collective operators in a trivial orbit basis."""
        return cls(
            basis=basis,
            n_sites=n_sites,
            x=collective_operator(
                n_sites,
                "X",
                basis.heads,
                basis.head_of_x,
                basis.denom,
            ),
            y=collective_operator(
                n_sites,
                "Y",
                basis.heads,
                basis.head_of_x,
                basis.denom,
            ),
            z=collective_operator(
                n_sites,
                "Z",
                basis.heads,
                basis.head_of_x,
                basis.denom,
            ),
            number=collective_operator(
                n_sites,
                "n",
                basis.heads,
                basis.head_of_x,
                basis.denom,
            ),
        )

    def one_site(self, site: int, operator: str) -> Array:
        """Return a one-site operator represented in the reduced basis.

        Parameters
        ----------
        site:
            Site index.
        operator:
            One of ``"I"``, ``"X"``, ``"Y"``, ``"Z"``, or ``"n"``.
        """
        basis_states = jnp.arange(1 << self.n_sites, dtype=jnp.uint32)
        ys, amplitude = single_site_action(basis_states, site, operator)

        return reduce_operator_from_action(
            self.basis.heads,
            self.basis.head_of_x,
            self.basis.denom,
            ys,
            amplitude,
        )

    def two_site(
        self,
        site_i: int,
        operator_i: str,
        site_j: int,
        operator_j: str,
    ) -> Array:
        """Return a two-site operator represented in the reduced basis."""
        return two_site_operator(
            site_i=site_i,
            operator_i=operator_i,
            site_j=site_j,
            operator_j=operator_j,
            heads=self.basis.heads,
            head_of_x=self.basis.head_of_x,
            denom=self.basis.denom,
            n_sites=self.n_sites,
        )
