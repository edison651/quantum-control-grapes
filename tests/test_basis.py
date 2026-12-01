import jax.numpy as jnp

from quantum_control_grapes import AtomArray2D, TrivialOrbitBasis
from quantum_control_grapes.basis import (
    full_born_probabilities,
    random_normalized_state,
    reduced_to_full_state,
    schmidt_matrix,
)


def test_reduced_to_full_state_preserves_norm_for_swap_orbit_basis():
    heads = jnp.array([0b00, 0b01, 0b11], dtype=jnp.uint32)
    head_of_x = jnp.array([0b00, 0b01, 0b01, 0b11], dtype=jnp.uint32)
    orbit_size_by_head = jnp.array([1, 2, 0, 1], dtype=jnp.int32)
    reduced_state = jnp.array([0.0, 1.0, 0.0], dtype=jnp.complex64)

    psi_full = reduced_to_full_state(
        reduced_state,
        heads,
        head_of_x,
        orbit_size_by_head,
    )

    expected = jnp.array([0.0, 1 / jnp.sqrt(2.0), 1 / jnp.sqrt(2.0), 0.0])

    assert jnp.allclose(jnp.linalg.norm(psi_full), 1.0)
    assert jnp.allclose(psi_full.real, expected)


def test_schmidt_matrix_little_endian_bell_state():
    psi_full = jnp.array([1.0, 0.0, 0.0, 1.0], dtype=jnp.complex64) / jnp.sqrt(2.0)

    matrix = schmidt_matrix(psi_full, n_sites=2, a_sites=(0,))
    weights = jnp.linalg.svd(matrix, compute_uv=False) ** 2

    assert jnp.allclose(jnp.sort(weights), jnp.array([0.5, 0.5]))


def test_two_site_ring_trivial_orbit_basis_public_properties():
    basis = AtomArray2D.from_coords(
        jnp.array([[0.0, 0.0], [1.0, 0.0]])
    ).trivial_orbit_basis()

    assert isinstance(basis, TrivialOrbitBasis)
    assert basis.n_sites == 2
    assert basis.full_size == 4
    assert basis.size == 3


def test_trivial_orbit_basis_product_state_entanglement_is_zero():
    basis = AtomArray2D.from_coords(
        jnp.array([[0.0, 0.0], [1.0, 0.0]])
    ).trivial_orbit_basis()
    reduced_state = jnp.array([[1.0], [0.0], [0.0]], dtype=jnp.complex64)

    spectrum = basis.entanglement_spectrum(reduced_state, a_sites=(0,))
    entropy = basis.entanglement_entropy(reduced_state, a_sites=(0,))

    assert spectrum.shape == (2,)
    assert jnp.allclose(jnp.sum(spectrum), 1.0)
    assert jnp.allclose(entropy, 0.0)


def test_full_born_probabilities_match_pure_state_and_normalize():
    import jax

    basis = AtomArray2D.ring(n_sites=5, nn_distance=1.0).trivial_orbit_basis()
    psi = random_normalized_state(jax.random.PRNGKey(0), basis.size)
    rho = jnp.outer(psi, psi.conj())

    probabilities = full_born_probabilities(basis, rho)
    expected = jnp.abs(basis.project_reduced_to_full(psi)) ** 2

    assert probabilities.shape == (basis.full_size,)
    assert jnp.allclose(probabilities, expected, atol=1e-6)
    assert jnp.allclose(jnp.sum(probabilities), 1.0, atol=1e-6)

    # Batch dimensions are kept; the maximally mixed state is normalized too.
    mixed = jnp.eye(basis.size, dtype=rho.dtype) / basis.size
    batch = full_born_probabilities(basis, jnp.stack([rho, mixed]))
    assert batch.shape == (2, basis.full_size)
    assert jnp.allclose(jnp.sum(batch, axis=-1), 1.0, atol=1e-6)
