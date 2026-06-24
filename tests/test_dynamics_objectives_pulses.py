import jax
import jax.numpy as jnp

from quantum_control_grapes.dynamics import evolve_state
from quantum_control_grapes.diagnostics import entanglement_spectrum, log_infidelity
from quantum_control_grapes.pulses import pulse_penalties, random_pulse_params


def test_evolve_state_preserves_norm_for_hermitian_hamiltonian():
    params = {
        "delta": jnp.array([0.0]),
        "sqrt_omega": jnp.array([1.0]),
        "sqrt_time": jnp.array([0.1]),
    }
    h_interaction = jnp.zeros((2, 2), dtype=jnp.complex64)
    controls = jnp.array(
        [
            [[0.0, 1.0], [1.0, 0.0]],
            [[1.0, 0.0], [0.0, 0.0]],
        ],
        dtype=jnp.complex64,
    )
    initial = jnp.array([1.0, 0.0], dtype=jnp.complex64)

    final = evolve_state(params, h_interaction, controls, initial)

    assert jnp.allclose(jnp.linalg.norm(final), 1.0)


def test_log_infidelity_is_zero_for_equal_states():
    state = jnp.array([1.0, 0.0], dtype=jnp.complex64)

    assert jnp.allclose(log_infidelity(state, state), 0.0)


def test_entanglement_spectrum_is_normalized():
    psi_full = jnp.array([1.0, 0.0, 0.0, 1.0], dtype=jnp.complex64) / jnp.sqrt(2.0)

    spectrum = entanglement_spectrum(psi_full, n_sites=2, a_sites=(0,))

    assert jnp.allclose(jnp.sum(spectrum), 1.0)
    assert jnp.allclose(spectrum, jnp.array([0.5, 0.5]))


def test_random_pulse_params_shapes_and_penalties_are_finite():
    params = random_pulse_params(
        jax.random.PRNGKey(0),
        num_params=4,
        max_omega=2.0,
        max_delta=3.0,
        max_duration=1.0,
        divisions=2,
    )

    values = pulse_penalties(params, jnp.array([3.0, 2.0, 1.0]))

    assert params["delta"].shape == (4,)
    assert params["sqrt_omega"].shape == (4,)
    assert params["sqrt_time"].shape == (4,)
    assert jnp.all(jnp.isfinite(values))
