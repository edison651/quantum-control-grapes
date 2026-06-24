"""Hamiltonian construction helpers."""

from __future__ import annotations
from quantum_control_grapes import ReducedOperators
from quantum_control_grapes import TrivialOrbitBasis
from quantum_control_grapes.operators import two_site_operator
import jax.numpy as jnp
from jax import Array


def euclidean_distance(coords: Array, site_i: int, site_j: int) -> Array:
    """Return the Euclidean distance between two lattice sites."""
    return jnp.linalg.norm(jnp.array(coords[site_i]) - jnp.array(coords[site_j]))


def nearest_distance_from_site_zero(coords: Array) -> Array:
    """Return the minimum distance from site 0 to another site."""
    distances = jnp.linalg.norm((coords[0] - coords[None, 1:]), axis=-1)
    return jnp.min(distances)


def rydberg_interaction(
    coords: Array,
    operators: ReducedOperators,
) -> Array:
    """Return the reduced Rydberg interaction Hamiltonian.

    This preserves the original dimensionless convention

        V_ij = (r_min / r_ij) ** 6,

    and builds

        H_int = sum_{i<j} V_ij n_i n_j.
    """
    min_distance = nearest_distance_from_site_zero(coords)

    interaction = jnp.zeros(
        (operators.dim, operators.dim),
        dtype=jnp.complex64,
    )

    for site_i in range(operators.n_sites - 1):
        for site_j in range(site_i + 1, operators.n_sites):
            coefficient = (
                min_distance / euclidean_distance(coords, site_i, site_j)
            ) ** 6.0

            interaction += coefficient * operators.two_site(
                site_i=site_i,
                operator_i="n",
                site_j=site_j,
                operator_j="n",
            )

    return interaction


def dipolar_xy_interaction(
    coords: Array,
    operators: ReducedOperators,
) -> Array:
    """Return a reduced dipolar XY interaction Hamiltonian.

    This uses the dimensionless convention

        J_ij = (r_min / r_ij) ** 3,

    and builds

        H_XY = sum_{i<j} J_ij (X_i X_j + Y_i Y_j).

    Here ``X`` and ``Y`` are Pauli operators, following the operator
    convention used by ``ReducedOperators``.
    """
    min_distance = nearest_distance_from_site_zero(coords)

    interaction = jnp.zeros(
        (operators.dim, operators.dim),
        dtype=jnp.complex64,
    )

    for site_i in range(operators.n_sites - 1):
        for site_j in range(site_i + 1, operators.n_sites):
            coefficient = (
                min_distance / euclidean_distance(coords, site_i, site_j)
            ) ** 3.0

            xx = operators.two_site(
                site_i=site_i,
                operator_i="X",
                site_j=site_j,
                operator_j="X",
            )
            yy = operators.two_site(
                site_i=site_i,
                operator_i="Y",
                site_j=site_j,
                operator_j="Y",
            )

            interaction += coefficient * (xx + yy)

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
