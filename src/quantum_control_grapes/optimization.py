"""Optax helpers for GRAPE optimization."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import optax
from jax import Array

from quantum_control_grapes.dynamics import evolution_log_infidelity
from quantum_control_grapes.pulses import penalties


def grape_cost(
    params: dict[str, Array],
    target_state: Array,
    h_interaction: Array,
    controls: Array,
    initial_state: Array,
    limits: Array,
    penalty_weights: Array,
) -> tuple[Array, Array]:
    """Return total GRAPE cost and physical log infidelity."""
    physical = evolution_log_infidelity(
        params, h_interaction, controls, initial_state, target_state
    )
    pulse_penalty = jnp.dot(penalties(params, limits), penalty_weights)
    return physical + pulse_penalty, physical


def make_optimizer(learning_rate: float, patience: int) -> optax.GradientTransformation:
    """Create the optimizer used by the original module."""
    return optax.chain(
        optax.adam(learning_rate),
        optax.contrib.reduce_on_plateau(
            patience=patience,
            factor=0.5,
            rtol=1e-3,
            cooldown=10,
            min_scale=1e-3,
        ),
    )


def train_step(
    params: dict[str, Array],
    opt_state: optax.OptState,
    target_state: Array,
    optimizer: optax.GradientTransformation,
    h_interaction: Array,
    controls: Array,
    initial_state: Array,
    limits: Array,
    penalty_weights: Array,
) -> tuple[dict[str, Array], optax.OptState, Array, Array]:
    """Run one Optax update step."""
    (value, aux), grad = jax.value_and_grad(
        lambda current_params: grape_cost(
            current_params,
            target_state,
            h_interaction,
            controls,
            initial_state,
            limits,
            penalty_weights,
        ),
        has_aux=True,
    )(params)
    updates, opt_state = optimizer.update(grad, opt_state, params, value=value)
    params = optax.apply_updates(params, updates)
    return params, opt_state, value, aux
