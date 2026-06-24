import jax
import jax.numpy as jnp
import optax

from quantum_control_grapes.diagnostics import log_infidelity
from quantum_control_grapes.optimization import (
    GRAPEProblem,
    QuantumOptimizer,
    edi_optimizer,
)


def target_state_cost(final_state):
    target = jnp.array([0.0, 1.0], dtype=jnp.complex64)
    return log_infidelity(target, final_state)


def pulse_regularizer(params):
    return 0.01 * jnp.sum(params["sqrt_omega"] ** 2)


def toy_params():
    return {
        "sqrt_time": jnp.array([0.2, 0.2, 0.2]),
        "delta": jnp.array([0.0, 0.0, 0.0]),
        "sqrt_omega": jnp.array([0.5, 0.5, 0.5]),
    }


def toy_problem(regularizers=()):
    drift = jnp.zeros((2, 2), dtype=jnp.complex64)
    x = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.complex64)
    number = jnp.array([[1.0, 0.0], [0.0, 0.0]], dtype=jnp.complex64)
    initial_state = jnp.array([1.0, 0.0], dtype=jnp.complex64)

    return GRAPEProblem(
        drift=drift,
        controls=(x, number),
        initial_state=initial_state,
        cost_fn=target_state_cost,
        regularizers=regularizers,
    )


def assert_same_pytree_structure(left, right):
    assert jax.tree.structure(left) == jax.tree.structure(right)


def test_grape_problem_cost_components_are_consistent():
    problem = toy_problem()
    params = toy_params()

    final_state = problem.evolve(params)
    physical = problem.physical_cost(params)
    regularization = problem.regularization_cost(params)
    total = problem.cost(params)
    total_aux, (physical_aux, regularization_aux) = problem.cost_with_aux(params)

    assert final_state.shape == (2,)
    assert physical.shape == ()
    assert regularization.shape == ()
    assert jnp.allclose(regularization, 0.0)
    assert jnp.allclose(total, physical + regularization)
    assert jnp.allclose(total_aux, total)
    assert jnp.allclose(physical_aux, physical)
    assert jnp.allclose(regularization_aux, regularization)


def test_grape_problem_regularization_contributes_to_total_cost():
    problem = toy_problem(regularizers=(pulse_regularizer,))
    params = toy_params()

    physical = problem.physical_cost(params)
    regularization = problem.regularization_cost(params)
    total, (physical_aux, regularization_aux) = problem.cost_with_aux(params)

    assert regularization > 0.0
    assert jnp.allclose(total, physical + regularization)
    assert jnp.allclose(physical_aux, physical)
    assert jnp.allclose(regularization_aux, regularization)


def test_quantum_optimizer_runs_tiny_problem_with_adam():
    params0 = toy_params()
    optimizer = QuantumOptimizer(
        optimizer=optax.adam(1e-2),
        num_steps=3,
        show_progress=False,
    )

    result = optimizer.run(toy_problem(), params0)

    assert result.losses.shape == (3,)
    assert result.physical_losses.shape == (3,)
    assert result.regularization_losses.shape == (3,)
    assert_same_pytree_structure(result.best_params, params0)


def test_quantum_optimizer_runs_tiny_problem_with_edi_optimizer():
    params0 = toy_params()
    optimizer = QuantumOptimizer(
        optimizer=edi_optimizer(optax.adam(1e-2), patience=1),
        num_steps=3,
        show_progress=False,
    )

    result = optimizer.run(toy_problem(regularizers=(pulse_regularizer,)), params0)

    assert result.losses.shape == (3,)
    assert result.physical_losses.shape == (3,)
    assert result.regularization_losses.shape == (3,)
    assert_same_pytree_structure(result.best_params, params0)
