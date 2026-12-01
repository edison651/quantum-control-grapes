import jax
import jax.numpy as jnp

from quantum_control_grapes.dynamics import evolve_state, lindblad_evolve_state
from quantum_control_grapes.pulses import random_pulse_params

PAULI_X = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.complex64)
PAULI_Z = jnp.array([[1.0, 0.0], [0.0, -1.0]], dtype=jnp.complex64)
NUMBER = jnp.array([[1.0, 0.0], [0.0, 0.0]], dtype=jnp.complex64)


def _two_qubit_setup():
    eye = jnp.eye(2, dtype=jnp.complex64)
    x_total = jnp.kron(PAULI_X, eye) + jnp.kron(eye, PAULI_X)
    n_total = jnp.kron(NUMBER, eye) + jnp.kron(eye, NUMBER)
    z_total = jnp.kron(PAULI_Z, eye) + jnp.kron(eye, PAULI_Z)
    h_interaction = jnp.kron(NUMBER, NUMBER)
    controls = jnp.array([x_total, n_total])
    params = random_pulse_params(
        jax.random.PRNGKey(3),
        num_params=6,
        max_omega=2.0,
        max_delta=2.0,
        max_duration=3.0,
    )
    initial = jnp.zeros((4,), dtype=jnp.complex64).at[-1].set(1.0)
    return params, h_interaction, controls, z_total, initial


def test_lindblad_without_jumps_matches_unitary_evolution():
    params, h_interaction, controls, _, initial = _two_qubit_setup()

    psi = evolve_state(params, h_interaction, controls, initial)
    rho = lindblad_evolve_state(params, h_interaction, controls, [], initial)

    assert jnp.allclose(rho, jnp.outer(psi, psi.conj()), atol=1e-4)


def test_lindblad_with_dephasing_is_a_valid_density_matrix():
    params, h_interaction, controls, z_total, initial = _two_qubit_setup()

    rho = lindblad_evolve_state(
        params, h_interaction, controls, [jnp.sqrt(0.5) * z_total], initial
    )
    purity = jnp.real(jnp.trace(rho @ rho))

    assert jnp.allclose(jnp.trace(rho), 1.0, atol=1e-5)
    assert jnp.allclose(rho, rho.conj().T, atol=1e-6)
    assert jnp.all(jnp.linalg.eigvalsh(rho) > -1e-5)
    assert purity < 1.0 - 1e-3
