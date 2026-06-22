"""Plotting helpers for pulse schedules."""

from __future__ import annotations

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from jax import Array

CMAP = plt.cm.Spectral


def plot_pulses(
    params: dict[str, Array],
    energy_scale: float | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot piecewise-constant detuning and Rabi-frequency controls."""
    delta = params["delta"]
    omega = params["sqrt_omega"] ** 2
    times = jnp.concatenate([jnp.array([0.0]), jnp.cumsum(params["sqrt_time"] ** 2)])
    delta_step = jnp.append(np.array(delta), delta[-1])
    omega_step = jnp.append(np.array(omega), omega[-1])

    fig, ax = plt.subplots(figsize=(6, 2))
    ax.step(times, delta_step, where="post", color=CMAP(1.0))
    ax.step(times, omega_step, where="post", color=CMAP(0.7))
    ax.fill_between(
        times,
        delta_step,
        step="post",
        color=CMAP(1.0),
        alpha=0.5,
        label=r"$\Delta$",
    )
    ax.fill_between(
        times,
        omega_step,
        step="post",
        color=CMAP(0.7),
        alpha=0.5,
        label=r"$\Omega$",
    )
    ax.set_xlabel("Jt", fontsize=10)
    ax.set_ylabel("Normalized", fontsize=10)
    ax.tick_params("both", labelsize=10)
    ax.legend(fontsize=10)
    ax.set_xlim(np.min(times), np.max(times))

    if energy_scale is not None:
        secax_x = ax.secondary_xaxis(
            "top",
            functions=(
                lambda x: x / (energy_scale / 1e3),
                lambda y: y * (energy_scale / 1e3),
            ),
        )
        secax_x.set_xlabel(r"Time $[n s]$ ")
        secax_y = ax.secondary_yaxis(
            "right",
            functions=(lambda x: x * energy_scale, lambda y: y / energy_scale),
        )
        secax_y.set_ylabel(r"rad/$\mu s$")

    return fig, ax
