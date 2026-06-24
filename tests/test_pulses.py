import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import pytest

from quantum_control_grapes.pulses import (
    RydbergPulses,
    amplitude_penalty,
    pulse_penalties,
    random_pulse_params,
    weighted_pulse_penalty,
)


def test_random_pulse_params_keys_and_shapes():
    params = random_pulse_params(
        key=jax.random.PRNGKey(0),
        num_params=4,
        max_omega=2.0,
        max_delta=3.0,
        max_duration=5.0,
        divisions=2,
    )

    assert set(params) == {"sqrt_time", "delta", "sqrt_omega"}
    assert params["sqrt_time"].shape == (4,)
    assert params["delta"].shape == (4,)
    assert params["sqrt_omega"].shape == (4,)


def test_random_pulse_params_requires_divisible_segments():
    with pytest.raises(ValueError, match="num_params must be divisible"):
        random_pulse_params(
            key=jax.random.PRNGKey(0),
            num_params=5,
            max_omega=2.0,
            max_delta=3.0,
            max_duration=5.0,
            divisions=2,
        )


def test_random_pulse_params_constant_time_when_not_random():
    params = random_pulse_params(
        key=jax.random.PRNGKey(0),
        num_params=4,
        max_omega=2.0,
        max_delta=3.0,
        max_duration=5.0,
        random_time=False,
    )

    assert jnp.allclose(params["sqrt_time"], params["sqrt_time"][0])


def test_pulse_penalties_shapes_scalar_and_finite_values():
    params = {
        "sqrt_time": jnp.array([0.1, 0.1, 0.1]),
        "delta": jnp.array([0.0, 0.2, -0.2]),
        "sqrt_omega": jnp.array([0.1, 0.2, 0.3]),
    }
    limits = jnp.array([1.0, 1.0, 1.0])
    weights = jnp.array([0.1, 0.2, 0.3])

    penalties = pulse_penalties(params, limits)
    weighted = weighted_pulse_penalty(params, limits, weights)

    assert penalties.shape == (3,)
    assert weighted.shape == ()
    assert jnp.all(jnp.isfinite(penalties))
    assert jnp.isfinite(weighted)


def test_amplitude_penalty_zero_inside_bounds_and_positive_outside():
    limits = jnp.array([1.0, 1.0, 1.0])
    inside = {
        "sqrt_time": jnp.array([0.1]),
        "delta": jnp.array([0.5]),
        "sqrt_omega": jnp.array([0.5]),
    }
    outside = {
        "sqrt_time": jnp.array([0.1]),
        "delta": jnp.array([1.5]),
        "sqrt_omega": jnp.array([2.0]),
    }

    assert jnp.allclose(amplitude_penalty(inside, limits), 0.0)
    assert amplitude_penalty(outside, limits) > 0.0


def test_rydberg_pulses_dimensionless_limits_and_random_shapes():
    pulses = RydbergPulses(
        omega_max=20.0,
        delta_max=10.0,
        time_max=3.0,
        num_segments=4,
        energy_scale=2.0,
    )

    params = pulses.random_normalized(jax.random.PRNGKey(0), divisions=2)

    assert jnp.allclose(pulses.omega_max_hat, 10.0)
    assert jnp.allclose(pulses.delta_max_hat, 5.0)
    assert jnp.allclose(pulses.time_max_hat, 6.0)
    assert jnp.allclose(pulses.limits(), jnp.array([5.0, 10.0, 6.0]))
    assert set(params) == {"sqrt_time", "delta", "sqrt_omega"}
    assert all(value.shape == (4,) for value in params.values())


def test_rydberg_pulses_physical_conversion_and_plot():
    pulses = RydbergPulses(
        omega_max=20.0,
        delta_max=10.0,
        time_max=3.0,
        num_segments=2,
        energy_scale=2.0,
    )
    params = {
        "sqrt_time": jnp.array([1.0, 2.0]),
        "delta": jnp.array([-0.5, 0.5]),
        "sqrt_omega": jnp.array([2.0, 3.0]),
    }

    physical = pulses.physical_pulses(params)
    fig, ax = pulses.plot(params)

    assert jnp.allclose(physical["Omega"], jnp.array([8.0, 18.0]))
    assert jnp.allclose(physical["Delta"], jnp.array([-1.0, 1.0]))
    assert jnp.allclose(physical["Time"], jnp.array([0.5, 2.0]))
    assert fig is ax.figure
    plt.close(fig)
