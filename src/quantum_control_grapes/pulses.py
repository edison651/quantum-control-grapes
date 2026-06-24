"""Pulse parameter helpers and regularization penalties."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from dataclasses import dataclass
from jax import Array

from quantum_control_grapes.plotting import plot_pulses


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
    """Generate random dimensionless pulse parameters.

    The returned dictionary uses the package control convention:
    ``tau = params["sqrt_time"] ** 2``, ``delta = params["delta"]``, and
    ``omega = params["sqrt_omega"] ** 2``. If ``random_time`` is false, all
    segments have the same square-root duration.
    """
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


def smoothness_penalty(
    params: dict[str, Array],
    limits: Array,
) -> Array:
    """Return the pulse smoothness penalty.

    Preserves the original convention:
    omega = sqrt_omega**2
    tau = sqrt_time**2
    """

    def first_derivative(values: Array, time: Array) -> Array:
        return jnp.nan_to_num(
            jnp.mean((values[1:] - values[:-1]) ** 2 / time[:-1]),
            nan=0.0,
        )

    omega = params["sqrt_omega"] ** 2
    delta = params["delta"]
    tau = params["sqrt_time"] ** 2

    return first_derivative(omega / limits[1], tau) + first_derivative(
        delta / limits[0],
        tau,
    )


def duration_penalty(
    params: dict[str, Array],
    limits: Array,
) -> Array:
    """Return the total-duration penalty."""
    tau = params["sqrt_time"] ** 2
    return jnp.exp((jnp.sum(tau) / limits[2]) ** 6)


def amplitude_penalty(
    params: dict[str, Array],
    limits: Array,
) -> Array:
    """Return amplitude-bound penalties for omega and delta."""
    omega = params["sqrt_omega"] ** 2
    delta = params["delta"]

    amplitude_omega = jnp.mean(jnp.maximum(0.0, omega - limits[1]) ** 2) / limits[1]

    amplitude_delta = (
        jnp.mean(jnp.maximum(0.0, delta - limits[0]) ** 2) / limits[0]
        + jnp.mean(jnp.maximum(0.0, -limits[0] - delta) ** 2) / limits[0]
    )

    return amplitude_omega + amplitude_delta


def pulse_penalties(
    params: dict[str, Array],
    limits: Array,
) -> Array:
    """Return the original penalty vector.

    Output convention:
        [smoothness, duration, amplitude]
    """
    return jnp.array(
        [
            smoothness_penalty(params, limits),
            duration_penalty(params, limits),
            amplitude_penalty(params, limits),
        ]
    )


def weighted_pulse_penalty(
    params: dict[str, Array],
    limits: Array,
    weights: Array,
) -> Array:
    """Return weighted pulse regularization."""
    return jnp.dot(pulse_penalties(params, limits), weights)


@dataclass(frozen=True)
class RydbergPulses:
    """Physical pulse bounds and helpers for dimensionless GRAPE parameters.

    The stored bounds are physical values. The ``*_hat`` properties divide
    frequency-like quantities by ``energy_scale`` and multiply time by
    ``energy_scale``.
    """

    omega_max: float
    delta_max: float
    time_max: float
    num_segments: int
    energy_scale: float

    @property
    def omega_max_hat(self) -> float:
        """Dimensionless maximum Rabi frequency."""
        return self.omega_max / self.energy_scale

    @property
    def delta_max_hat(self) -> float:
        """Dimensionless maximum detuning."""
        return self.delta_max / self.energy_scale

    @property
    def time_max_hat(self) -> float:
        """Dimensionless maximum duration."""
        return self.time_max * self.energy_scale

    def random_normalized(
        self,
        key: Array,
        divisions: int | None = None,
        random_time: bool = False,
        frac_max_duration: float = 0.6,
        frac_amp: float = 1.0,
    ) -> dict[str, Array]:
        """Generate random dimensionless pulse parameters."""
        return random_pulse_params(
            key=key,
            num_params=self.num_segments,
            max_omega=self.omega_max_hat,
            max_delta=self.delta_max_hat,
            max_duration=self.time_max_hat,
            divisions=divisions,
            random_time=random_time,
            frac_max_duration=frac_max_duration,
            frac_amp=frac_amp,
        )

    def physical_pulses(self, params: dict[str, Array]) -> dict[str, Array]:
        """Convert dimensionless parameters to physical pulse values.

        The convention is ``Omega = sqrt_omega**2 * energy_scale``,
        ``Delta = delta * energy_scale``, and
        ``Time = sqrt_time**2 / energy_scale``.
        """
        return {
            "Omega": params["sqrt_omega"] ** 2 * self.energy_scale,
            "Delta": params["delta"] * self.energy_scale,
            "Time": params["sqrt_time"] ** 2 / self.energy_scale,
        }

    def get_real_pulses(self, params: dict[str, Array]) -> dict[str, Array]:
        """Return physical pulse values.

        This compatibility wrapper delegates to :meth:`physical_pulses`.
        """
        return self.physical_pulses(params)

    def plot(
        self,
        params: dict[str, Array],
    ) -> tuple[plt.Figure, plt.Axes]:
        """Plot dimensionless pulse parameters with physical secondary axes."""
        return plot_pulses(
            params=params,
            energy_scale=self.energy_scale,
        )

    def limits(self) -> Array:
        """Return dimensionless limits [Delta_max, Omega_max, Time_max]."""
        return jnp.array(
            [
                self.delta_max_hat,
                self.omega_max_hat,
                self.time_max_hat,
            ]
        )
