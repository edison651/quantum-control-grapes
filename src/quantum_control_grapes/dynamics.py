"""Time evolution kernels for piecewise-constant GRAPE controls."""

from __future__ import annotations

import dynamiqs as dq
import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import expm

from quantum_control_grapes.diagnostics import log_infidelity
from quantum_control_grapes.operators import expectation_value


def step_hamiltonian(
    h_interaction: Array,
    controls: tuple[Array, Array] | list[Array],
    delta: Array,
    omega: Array,
) -> Array:
    """Return ``H_int - delta*n + 0.5*omega*X`` for one time step."""
    return h_interaction - delta * controls[1] + 0.5 * omega * controls[0]


@jax.jit
def evolve_state(
    params: dict[str, Array], h_interaction: Array, controls: Array, state: Array
) -> Array:
    """Evolve a state under piecewise-constant controls."""
    delta = params["delta"]
    omega = params["sqrt_omega"] ** 2
    tau = params["sqrt_time"] ** 2

    def loop_body(step: int, carry: Array) -> Array:
        propagator = expm(
            -1.0j
            * tau[step]
            * step_hamiltonian(
                h_interaction,
                controls,
                delta[step],
                omega[step],
            )
        )
        return propagator @ carry

    return jax.lax.fori_loop(0, delta.shape[-1], loop_body, state)


@jax.jit
def evolution_log_infidelity(
    params: dict[str, Array],
    h_interaction: Array,
    controls: Array,
    initial_state: Array,
    target_state: Array,
) -> Array:
    """Return final-state log infidelity after piecewise-constant evolution."""
    final_state = evolve_state(params, h_interaction, controls, initial_state)
    return log_infidelity(target_state, final_state)


@jax.jit
def evolve_state_with_observables(
    params: dict[str, Array],
    h_interaction: Array,
    controls: Array,
    initial_state: Array,
    observable: Array,
) -> tuple[Array, Array]:
    """Evolve a state and record observable values after each time step."""
    delta = params["delta"]
    omega = params["sqrt_omega"] ** 2
    tau = params["sqrt_time"] ** 2
    n_steps = delta.shape[-1]

    history = jnp.zeros((n_steps,), dtype=jnp.float32)

    def loop_body(step: int, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        state, values = carry
        propagator = expm(
            -1.0j
            * tau[step]
            * step_hamiltonian(
                h_interaction,
                controls,
                delta[step],
                omega[step],
            )
        )
        state = propagator @ state
        value = expectation_value(observable, jnp.expand_dims(state, (0, 2)))[0]
        values = values.at[step].set(value)
        return state, values

    return jax.lax.fori_loop(0, n_steps, loop_body, (initial_state, history))


def solve_with_dynamiqs(
    params: dict[str, Array],
    controls: tuple[Array, Array] | list[Array],
    h0: Array,
    initial_state: Array,
    simulation_steps: int = 500,
) -> object:
    """Run Dynamiqs time evolution.

    This is runtime integration code and is not intended to be used inside
    ``jax.jit``.
    """
    time_steps = jnp.concatenate(
        [jnp.array([0.0]), jnp.cumsum(params["sqrt_time"] ** 2)]
    )
    simulation_time = jnp.linspace(0.0, time_steps[-1], simulation_steps)
    hcx = dq.pwc(time_steps, 0.5 * params["sqrt_omega"] ** 2, controls[0])
    hcn = dq.pwc(time_steps, params["delta"], controls[1])

    return dq.sesolve(
        h0 - hcn + hcx,
        initial_state,
        simulation_time,
        options=dq.Options(progress_meter=None, save_states=True),
        solver=dq.solver.Kvaerno3(
            rtol=1e-6,
            atol=1e-6,
            max_steps=int(1e8),
        ),
    )
