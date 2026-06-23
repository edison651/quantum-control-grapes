"""Hamiltonian construction helpers."""

from __future__ import annotations
from quantum_control_grapes import ReducedOperators
from quantum_control_grapes import TrivialOrbitBasis
from quantum_control_grapes.operators import two_site_operator
import jax.numpy as jnp
from jax import Array

from quantum_control_grapes.operators import (
    reduce_operator_from_action,
    two_body_operator_action,
)


def euclidean_distance(coords: Array, site_i: int, site_j: int) -> Array:
    """Return the Euclidean distance between two lattice sites."""
    return jnp.linalg.norm(jnp.array(coords[site_i]) - jnp.array(coords[site_j]))


def nearest_distance_from_site_zero(coords: Array) -> Array:
    """Return the minimum distance from site 0 to another site."""
    distances = jnp.linalg.norm((coords[0] - coords[None, 1:]), axis=-1)
    return jnp.min(distances)


def rydberg_interaction(
    coords: Array,
    heads: Array,
    head_of_x: Array,
    denom: Array,
    n_sites: int,
) -> Array:
    """Return the reduced Rydberg interaction Hamiltonian.

    This preserves the original dimensionless convention
    ``V_ij = (r_min / r_ij) ** 6``.
    """
    min_distance = nearest_distance_from_site_zero(coords)
    basis_states = jnp.arange(1 << n_sites, dtype=jnp.uint32)
    reduced_size = heads.shape[0]
    interaction = jnp.zeros((reduced_size, reduced_size), dtype=jnp.complex64)

    for site_i in range(n_sites - 1):
        for site_j in range(site_i + 1, n_sites):
            ys, amplitude = two_body_operator_action(
                basis_states, site_i, "n", site_j, "n"
            )
            reduced = reduce_operator_from_action(
                heads, head_of_x, denom, ys, amplitude
            )
            coefficient = (
                min_distance / euclidean_distance(coords, site_i, site_j)
            ) ** 6.0
            interaction += coefficient * reduced

    return interaction


def rydberg_energy_scale(coords: Array, c6: float) -> Array:
    """Return ``c6 / r_min**6`` using the original unit convention."""
    atom_distance = nearest_distance_from_site_zero(coords)
    return c6 / atom_distance**6


def driven_rydberg_hamiltonian(
    interaction: Array,
    operators: ReducedOperators,
    omega: float | Array,
    delta: float | Array,
) -> Array:
    """Return the reduced driven Rydberg Hamiltonian.

    The convention is

        H = H_int - Delta * N + (Omega / 2) * X,

    where ``N`` is the collective occupation operator stored as
    ``operators.number``.
    """
    return interaction - delta * operators.number + 0.5 * omega * operators.x



def transverse_field_ising_hamiltonian(
    basis: TrivialOrbitBasis,
    operators: ReducedOperators,
    edges: tuple[Array, Array],
    n_sites: int,
    coupling: float | Array = 1.0,
    transverse_field: float | Array = 1.0,
) -> Array:
    """Return the transverse-field Ising Hamiltonian in the reduced basis.

    The convention is

        H = -J sum_<i,j> Z_i Z_j - h sum_i X_i,

    where ``edges`` defines the interacting pairs ``<i,j>``.
    """
    u, v = edges

    interaction = jnp.zeros((basis.size, basis.size), dtype=jnp.complex64)

    for site_i, site_j in zip(map(int, u), map(int, v), strict=False):
        interaction += two_site_operator(
            site_i=site_i,
            operator_i="Z",
            site_j=site_j,
            operator_j="Z",
            heads=basis.heads,
            head_of_x=basis.head_of_x,
            denom=basis.denom,
            n_sites=n_sites,
        )

    return -coupling * interaction - transverse_field * operators.x