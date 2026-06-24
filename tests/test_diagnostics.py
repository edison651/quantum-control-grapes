import jax.numpy as jnp

from quantum_control_grapes.diagnostics import (
    entanglement_spectrum,
    entropy,
    entropy_from_full_state,
    log_infidelity,
    ratio_spacing_normal,
)


def test_entropy_for_pure_and_uniform_distributions():
    assert jnp.allclose(entropy(jnp.array([1.0, 0.0])), 0.0)
    assert jnp.allclose(entropy(jnp.array([0.5, 0.5])), jnp.log(2.0))


def test_ratio_spacing_normal_for_sorted_spectrum():
    values = jnp.array([0.0, 1.0, 3.0, 6.0])

    ratios = ratio_spacing_normal(values)

    assert jnp.allclose(ratios, jnp.array([0.5, 2.0 / 3.0]))


def test_log_infidelity_of_identical_normalized_states_is_zero():
    target = jnp.array([1.0, 1.0j], dtype=jnp.complex64) / jnp.sqrt(2.0)

    assert jnp.allclose(log_infidelity(target, target), 0.0, atol=1e-6)


def test_entanglement_spectrum_is_normalized_for_product_state():
    psi_full = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.complex64)

    spectrum = entanglement_spectrum(psi_full, n_sites=2, a_sites=(0,))
    entanglement = entropy_from_full_state(psi_full, n_sites=2, a_sites=(0,))

    assert jnp.allclose(jnp.sum(spectrum), 1.0)
    assert jnp.allclose(entanglement, 0.0)
