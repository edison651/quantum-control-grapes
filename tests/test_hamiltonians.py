import jax.numpy as jnp

from quantum_control_grapes import AtomArray2D
from quantum_control_grapes.hamiltonians import (
    dipolar_xy_interaction,
    driven_rydberg_hamiltonian,
    euclidean_distance,
    nearest_distance_from_site_zero,
    rydberg_interaction,
    transverse_field_ising_hamiltonian,
)


def assert_hermitian(matrix):
    assert jnp.allclose(matrix, matrix.conj().T)


def test_transverse_field_ising_hamiltonian_shape_and_hermiticity():
    array = AtomArray2D.ring(n_sites=3)
    basis = array.trivial_orbit_basis()
    ops = array.reduced_operators()

    hamiltonian = transverse_field_ising_hamiltonian(
        basis=basis,
        operators=ops,
        edges=array.edges_by_distance(),
        n_sites=array.n_sites,
        coupling=0.7,
        transverse_field=0.3,
    )

    assert hamiltonian.shape == (basis.size, basis.size)
    assert_hermitian(hamiltonian)


def test_rydberg_interaction_shape_hermiticity_and_operator_sum():
    array = AtomArray2D.ring(n_sites=3)
    ops = array.reduced_operators()

    interaction = rydberg_interaction(array.coords, ops)
    expected = jnp.zeros_like(interaction)
    min_distance = nearest_distance_from_site_zero(array.coords)

    for site_i in range(array.n_sites - 1):
        for site_j in range(site_i + 1, array.n_sites):
            coefficient = (
                min_distance / euclidean_distance(array.coords, site_i, site_j)
            ) ** 6
            expected += coefficient * ops.two_site(site_i, "n", site_j, "n")

    assert interaction.shape == (ops.dim, ops.dim)
    assert_hermitian(interaction)
    assert jnp.allclose(interaction, expected)


def test_dipolar_xy_interaction_shape_and_hermiticity():
    array = AtomArray2D.ring(n_sites=3)
    ops = array.reduced_operators()

    interaction = dipolar_xy_interaction(array.coords, ops)

    assert interaction.shape == (ops.dim, ops.dim)
    assert_hermitian(interaction)


def test_driven_rydberg_hamiltonian_shape_hermiticity_and_zero_drive_limit():
    array = AtomArray2D.ring(n_sites=3)
    ops = array.reduced_operators()
    interaction = rydberg_interaction(array.coords, ops)

    hamiltonian = driven_rydberg_hamiltonian(
        interaction=interaction,
        operators=ops,
        omega=0.4,
        delta=-0.2,
    )
    zero_drive = driven_rydberg_hamiltonian(
        interaction=interaction,
        operators=ops,
        omega=0.0,
        delta=0.0,
    )

    assert hamiltonian.shape == (ops.dim, ops.dim)
    assert_hermitian(hamiltonian)
    assert jnp.allclose(zero_drive, interaction)
