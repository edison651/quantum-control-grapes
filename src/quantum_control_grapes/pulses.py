"""Pulse parameter helpers and regularization penalties."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array


def random_pulse_params(
    key: Array,
    num_params: int,
    max_omega: float,
    max_delta: float,
    max_duration: float,
    divisions: int | None = None,
    random_time: bool = False,
    frac_max_duration: float = 0.6,
    frac_amp: float = 1.0,
) -> dict[str, Array]:
    """Generate random pulse parameters with the old square-root parameterization."""
    n_divisions = num_params if divisions is None else divisions
    if num_params % n_divisions != 0:
        raise ValueError("num_params must be divisible by divisions.")

    c_omega = frac_amp * max_omega
    c_delta = frac_amp * max_delta
    repeated_width = int(num_params / n_divisions)
    time_value = jnp.sqrt(frac_max_duration * max_duration / num_params)

    if random_time:
        lower = jnp.array([0.0, -c_delta, 0.0])
        upper = jnp.array([time_value, c_delta, jnp.sqrt(c_omega)])
        initial = jax.random.uniform(
            key,
            minval=lower[:, None],
            maxval=upper[:, None],
            shape=(3, n_divisions),
        )
        params = jnp.repeat(initial, repeated_width, axis=-1)
        return {
            "sqrt_time": params[0],
            "delta": params[1],
            "sqrt_omega": params[2],
        }

    lower = jnp.array([-c_delta, 0.0])
    upper = jnp.array([c_delta, jnp.sqrt(c_omega)])
    initial = jax.random.uniform(
        key,
        minval=lower[:, None],
        maxval=upper[:, None],
        shape=(2, n_divisions),
    )
    params = jnp.repeat(initial, repeated_width, axis=-1)
    return {
        "sqrt_time": time_value * jnp.ones(num_params),
        "delta": params[0],
        "sqrt_omega": params[1],
    }


@jax.jit
def penalties(params: dict[str, Array], limits: Array) -> Array:
    """Return smoothness, duration, and amplitude penalties.

    The formulas preserve the original module's numerical behavior.
    """

    def first_derivative(values: Array, time: Array) -> Array:
        return jnp.nan_to_num(
            jnp.mean(((values[1:] - values[:-1]) ** 2 / time[:-1])),
            nan=0.0,
        )

    omega = params["sqrt_omega"] ** 2
    delta = params["delta"]
    tau = params["sqrt_time"] ** 2

    smoothness = first_derivative(omega / limits[1], tau) + first_derivative(
        delta / limits[0], tau
    )
    amplitude_x = jnp.mean(jnp.maximum(0.0, omega - limits[1]) ** 2) / limits[1]
    amplitude_t = jnp.exp((jnp.sum(tau) / limits[2]) ** 6)
    amplitude_z = (
        jnp.mean(jnp.maximum(0.0, delta - limits[0]) ** 2) / limits[0]
        + jnp.mean(jnp.maximum(0.0, -limits[0] - delta) ** 2) / limits[0]
    )
    return jnp.array([smoothness, amplitude_t, amplitude_x + amplitude_z])
