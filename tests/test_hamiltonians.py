import jax.numpy as jnp

from quantum_control_grapes.hamiltonians import rydberg_interaction
from quantum_control_grapes.symmetries import build_trivial_orbit_basis


def test_rydberg_interaction_two_sites_is_hermitian():
    coords = jnp.array([[0.0, 0.0], [1.0, 0.0]])
    permutations = jnp.array([[0, 1], [1, 0]], dtype=jnp.int32)
    heads, head_of_x, _, _, denom = build_trivial_orbit_basis(permutations, n_sites=2)

    hamiltonian = rydberg_interaction(coords, heads, head_of_x, denom, n_sites=2)

    assert jnp.allclose(hamiltonian, hamiltonian.conj().T)
    assert jnp.allclose(jnp.diag(hamiltonian), jnp.array([1.0, 0.0, 0.0]))
