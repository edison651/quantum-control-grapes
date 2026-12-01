"""Optax helpers for GRAPE optimization."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import optax
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from jax import Array
from tqdm.auto import tqdm

from quantum_control_grapes.dynamics import evolve_state

Params = dict[str, Array]
StateCostFn = Callable[[Array], Array]
Regularizer = Callable[[Params], Array]


def edi_optimizer(
    optimizer: optax.GradientTransformation,
    patience: int,
    factor: float = 0.5,
    rtol: float = 1e-3,
    cooldown: int = 10,
    min_scale: float = 1e-3,
) -> optax.GradientTransformationExtraArgs:
    """Add the original reduce-on-plateau schedule to any Optax optimizer.

    Parameters
    ----------
    optimizer:
        Base Optax optimizer, for example ``optax.adam(1e-2)``,
        ``optax.sgd(1e-2)``, or ``optax.adamw(1e-2)``.

    patience:
        Number of steps without improvement before reducing the update scale.

    Returns
    -------
    optax.GradientTransformationExtraArgs
        Optimizer that expects ``value=loss`` in ``optimizer.update``.
    """
    return optax.chain(
        optax.with_extra_args_support(optimizer),
        optax.contrib.reduce_on_plateau(
            patience=patience,
            factor=factor,
            rtol=rtol,
            cooldown=cooldown,
            min_scale=min_scale,
        ),
    )


def make_train_step(cost_fn: Callable[[Params], tuple[Array, object]], optimizer):
    """Create a jitted Optax step for a cost function returning ``(loss, aux)``."""
    optimizer = optax.with_extra_args_support(optimizer)

    @jax.jit
    def train_step(params, opt_state):
        (loss, aux), grads = jax.value_and_grad(cost_fn, has_aux=True)(params)
        updates, opt_state = optimizer.update(grads, opt_state, params, value=loss)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss, aux

    return train_step


@dataclass(frozen=True)
class OptimizationResult:
    """Result of a GRAPE optimization run."""

    params: Params
    losses: Array
    physical_losses: Array
    regularization_losses: Array
    best_params: Params
    best_loss: Array
    best_physical_loss: Array


@dataclass(frozen=True)
class QuantumOptimizer:
    """JAX/Optax optimizer for a GRAPEProblem.

    The optimizer is independent of the physical model. It only minimizes
    ``problem.cost(params)`` using the chosen Optax optimizer.

    If ``show_progress=True``, a tqdm progress bar displays both the physical
    cost and the total regularized cost.
    """

    optimizer: optax.GradientTransformation
    num_steps: int = 1000
    show_progress: bool = True

    def make_train_step(self, problem: GRAPEProblem):
        """Create a jitted training step for a fixed GRAPE problem."""
        optimizer = optax.with_extra_args_support(self.optimizer)

        def loss_with_aux(params: Params):
            return problem.cost_with_aux(params)

        @jax.jit
        def train_step(params: Params, opt_state):
            (loss, (physical_loss, regularization_loss)), grads = jax.value_and_grad(
                loss_with_aux,
                has_aux=True,
            )(params)

            updates, opt_state = optimizer.update(
                grads,
                opt_state,
                params,
                value=loss,
            )

            params = optax.apply_updates(params, updates)

            return params, opt_state, loss, physical_loss, regularization_loss

        return train_step

    def run(
        self,
        problem: GRAPEProblem,
        params0: Params,
    ) -> OptimizationResult:
        """Run the optimization loop."""
        train_step = self.make_train_step(problem)

        params = params0
        opt_state = optax.with_extra_args_support(self.optimizer).init(params)

        losses = []
        physical_losses = []
        regularization_losses = []

        best_loss = jnp.inf
        best_physical_loss = jnp.inf
        best_params = params0

        iterator = range(self.num_steps)

        if self.show_progress:
            iterator = tqdm(iterator, desc="Optimizing", leave=True)
        seo = int(params["sqrt_omega"].size * 0.03)
        tozero = jnp.concatenate(
            [
                jnp.arange(0, seo),
                jnp.arange(params["sqrt_omega"].size - seo, params["sqrt_omega"].size),
            ]
        )
        for j in iterator:
            if j % 200 == 0:
                params["sqrt_omega"] = params["sqrt_omega"].at[tozero].set(0.0)

            (
                params,
                opt_state,
                loss,
                physical_loss,
                regularization_loss,
            ) = train_step(params, opt_state)

            losses.append(loss)
            physical_losses.append(physical_loss)
            regularization_losses.append(regularization_loss)

            if float(loss) < float(best_loss):
                best_loss = loss
                best_physical_loss = physical_loss
                best_params = params

            if self.show_progress:
                iterator.set_postfix(
                    {
                        "phys": f"{float(physical_loss):.4e}",
                        "reg": f"{float(regularization_loss):.4e}",
                        "total": f"{float(loss):.4e}",
                    }
                )

        return OptimizationResult(
            params=params,
            losses=jnp.asarray(losses),
            physical_losses=jnp.asarray(physical_losses),
            regularization_losses=jnp.asarray(regularization_losses),
            best_params=best_params,
            best_loss=best_loss,
            best_physical_loss=best_physical_loss,
        )


@dataclass(frozen=True)
class GRAPEProblem:
    """Fixed data defining a GRAPE optimization problem.

    Parameters
    ----------
    drift:
        Interaction Hamiltonian ``H_interaction``.
    controls:
        Sequence with ``controls[0] = X`` and ``controls[1] = N``.
    initial_state:
        State evolved from the piecewise-constant pulse parameters.
    cost_fn:
        Function mapping ``final_state`` to a scalar physical cost.
    regularizers:
        Optional functions mapping ``params`` to scalar regularization costs.
    """

    drift: Array
    controls: Sequence[Array]
    initial_state: Array
    cost_fn: StateCostFn
    regularizers: tuple[Regularizer, ...] = ()

    def evolve(self, params: dict[str, Array]) -> Array:
        """Return the final state after GRAPE pulse evolution."""
        return evolve_state(
            state=self.initial_state,
            h_interaction=self.drift,
            controls=self.controls,
            params=params,
        )

    def physical_cost(self, params: dict[str, Array]) -> Array:
        """Return ``cost_fn(final_state)``."""
        final_state = self.evolve(params)
        return self.cost_fn(final_state)

    def regularization_cost(self, params: Params) -> Array:
        """Return the total regularization cost."""
        total = jnp.array(0.0)

        for regularizer in self.regularizers:
            total = total + regularizer(params)

        return total

    def cost(self, params: dict[str, Array]) -> Array:
        """Return physical cost plus regularization cost."""
        return self.physical_cost(params) + self.regularization_cost(params)

    def cost_with_aux(self, params: Params) -> tuple[Array, tuple[Array, Array]]:
        """Return total cost and auxiliary cost components.

        Returns
        -------
        total_cost:
            physical_cost + regularization_cost

        aux:
            (physical_cost, regularization_cost)
        """
        physical = self.physical_cost(params)
        regularization = self.regularization_cost(params)
        total = physical + regularization

        return total, (physical, regularization)
