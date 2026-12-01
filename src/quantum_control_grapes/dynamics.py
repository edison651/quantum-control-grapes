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


def lindblad_evolve_state(
    params: dict[str, Array],
    h_interaction: Array,
    controls: Array,
    jump_ops: list[Array],
    initial_state: Array,
    method: dq.method.Method | None = None,
) -> Array:
    """Evolve a state under piecewise-constant controls with the Lindblad equation.

    This is the open-system counterpart of :func:`evolve_state` and uses the
    same parameter and Hamiltonian conventions:

        H(t) = H_int - delta_k * controls[1] + 0.5 * omega_k * controls[0]

    on segment ``k``, with ``delta = params["delta"]``,
    ``omega = params["sqrt_omega"] ** 2`` and segment durations
    ``tau = params["sqrt_time"] ** 2``. The density matrix obeys

        d rho / dt = -i [H(t), rho] + sum_k D[L_k] rho,

    integrated with Dynamiqs ``mesolve``.

    Units follow :func:`evolve_state`: everything is dimensionless, with
    frequencies divided by ``energy_scale`` and times multiplied by it. A
    physical rate ``gamma`` (same units as ``energy_scale``) therefore enters
    a jump operator as ``sqrt(gamma / energy_scale) * L``.

    The function is JAX-traceable and can be used with ``jax.vmap`` and
    ``jax.jit`` (``jump_ops`` and ``method`` are static).

    Parameters
    ----------
    params:
        Pulse parameters with keys ``"delta"``, ``"sqrt_omega"`` and
        ``"sqrt_time"``, each of shape ``(n_segments,)``.
    h_interaction:
        Time-independent (drift) Hamiltonian with shape ``(dim, dim)``.
    controls:
        Control operators ``[X_control, N_control]`` with shape ``(2, dim, dim)``.
    jump_ops:
        List of jump operators, each with shape ``(dim, dim)``. An empty list
        gives unitary evolution.
    initial_state:
        Initial ket with shape ``(dim,)`` or ``(dim, 1)``, or density matrix
        with shape ``(dim, dim)``.
    method:
        Dynamiqs integration method. Defaults to ``dq.method.Tsit5()``.

    Returns
    -------
    rho_final:
        Final density matrix with shape ``(dim, dim)``.
    """
    delta = params["delta"]
    omega = params["sqrt_omega"] ** 2
    tau = params["sqrt_time"] ** 2

    segment_edges = jnp.concatenate([jnp.zeros((1,), dtype=tau.dtype), jnp.cumsum(tau)])
    hamiltonian = (
        h_interaction
        - dq.pwc(segment_edges, delta, controls[1])
        + dq.pwc(segment_edges, 0.5 * omega, controls[0])
    )

    if initial_state.ndim == 1:
        initial_state = initial_state[:, None]
    if initial_state.shape[-1] == 1:
        initial_state = initial_state @ initial_state.conj().T

    result = dq.mesolve(
        hamiltonian,
        list(jump_ops),
        initial_state,
        jnp.stack([segment_edges[0], segment_edges[-1]]),
        method=dq.method.Tsit5() if method is None else method,
        options=dq.Options(progress_meter=False, save_states=False),
    )
    return result.final_state.to_jax()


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
