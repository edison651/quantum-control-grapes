"""Generate random-pulse ensembles under collective dephasing and save Born probabilities.

For every dephasing rate ``gamma`` the same ensemble of random piecewise-constant
pulses is evolved with :func:`lindblad_evolve_state`, starting from the
all-ground state, on a Rydberg ring in the trivial symmetry sector. Each final
reduced density matrix is mapped to full-Hilbert-space Born probabilities with
:func:`full_born_probabilities`. The unitary reference (``gamma = 0``) uses
:func:`evolve_state`.

The output ``.npz`` file contains

* ``gammas``: dephasing rates in 1/us, shape ``(n_gamma,)``;
* ``probabilities``: shape ``(n_gamma, num_pulses, 2**n_sites)``;
* ``probabilities_unitary``: shape ``(num_pulses, 2**n_sites)``;
* the physical and numerical settings used (scalars).

The file is rewritten after every ``gamma`` so a crash keeps finished results.
Generated data should not be committed (``examples/data/`` is git-ignored).

Usage::

    uv run python examples/generate_noise_ensembles.py
    uv run python examples/generate_noise_ensembles.py --num-pulses 10 --output /tmp/test.npz
    uv run python examples/generate_noise_ensembles.py --help
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax

# 64-bit is needed: Lindblad tolerances of 1e-8 are below the float32 floor.
jax.config.update("jax_enable_x64", True)

import dynamiqs as dq  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402

import quantum_control_grapes as qc  # noqa: E402
from quantum_control_grapes.basis import full_born_probabilities  # noqa: E402
from quantum_control_grapes.dynamics import (  # noqa: E402
    evolve_state,
    lindblad_evolve_state,
)
from quantum_control_grapes.hamiltonians import (  # noqa: E402
    rydberg_energy_scale,
    rydberg_interaction,
)
from quantum_control_grapes.pulses import RydbergPulses  # noqa: E402

DEFAULT_OUTPUT = Path(__file__).parent / "data" / "noise_ensembles_N9_d7.npz"


def parse_args() -> argparse.Namespace:
    """Parse command-line settings (defaults match ``noise.ipynb``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-sites", type=int, default=9)
    parser.add_argument("--atom-distance", type=float, default=7.0, help="um")
    parser.add_argument("--c6", type=float, default=865723.02)
    parser.add_argument("--total-time", type=float, default=6.0, help="us")
    parser.add_argument("--omega-max", type=float, default=12.0)
    parser.add_argument("--delta-max", type=float, default=20.0)
    parser.add_argument("--num-segments", type=int, default=30)
    parser.add_argument("--num-pulses", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--gamma-min-exp", type=float, default=-5.0)
    parser.add_argument("--gamma-max-exp", type=float, default=1.0)
    parser.add_argument("--num-gammas", type=int, default=7)
    parser.add_argument("--tolerance", type=float, default=1e-8, help="rtol = atol")
    parser.add_argument("--max-steps", type=int, default=2_000_000)
    parser.add_argument(
        "--chunk-size", type=int, default=50, help="pulses per batched solve"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    """Generate the ensembles and write them to ``--output``."""
    args = parse_args()
    dq.set_precision("double")

    gammas = np.logspace(args.gamma_min_exp, args.gamma_max_exp, args.num_gammas)

    ring = qc.AtomArray2D.ring(n_sites=args.n_sites, nn_distance=args.atom_distance)
    basis = ring.trivial_orbit_basis()
    ops = qc.ReducedOperators.from_basis(basis=basis, n_sites=args.n_sites)
    energy_scale = float(rydberg_energy_scale(ring.coords, args.c6))

    h_interaction = rydberg_interaction(ring.coords, ops).astype(jnp.complex128)
    controls = jnp.array([ops.x, ops.number]).astype(jnp.complex128)
    z_total = ops.z.astype(jnp.complex128)
    # All atoms in |g> (bit = 1 on every site -> last orbit head).
    initial_state = jnp.zeros(basis.size, dtype=jnp.complex128).at[-1].set(1.0)

    pulses = RydbergPulses(
        omega_max=args.omega_max,
        delta_max=args.delta_max,
        time_max=args.total_time,
        num_segments=args.num_segments,
        energy_scale=energy_scale,
    )
    keys = jax.random.split(jax.random.PRNGKey(args.seed), args.num_pulses)
    params = jax.vmap(
        lambda key: pulses.random_normalized(key, frac_max_duration=1.0, frac_amp=1.0)
    )(keys)
    params = jax.tree.map(lambda a: a.astype(jnp.float64), params)

    method = dq.method.Tsit5(
        rtol=args.tolerance, atol=args.tolerance, max_steps=args.max_steps
    )

    print(
        f"N = {args.n_sites}, d = {args.atom_distance} um, T = {args.total_time} us, "
        f"reduced dim = {basis.size}, E = {energy_scale:.3f} rad/us, "
        f"{args.num_pulses} pulses",
        flush=True,
    )

    pure_states = jax.vmap(
        lambda p: evolve_state(p, h_interaction, controls, initial_state)
    )(params)
    probabilities_unitary = np.asarray(
        jax.vmap(lambda s: jnp.abs(basis.project_reduced_to_full(s)) ** 2)(pure_states)
    )

    metadata = {
        "n_sites": args.n_sites,
        "atom_distance": args.atom_distance,
        "c6": args.c6,
        "energy_scale": energy_scale,
        "total_time": args.total_time,
        "omega_max": args.omega_max,
        "delta_max": args.delta_max,
        "num_segments": args.num_segments,
        "num_pulses": args.num_pulses,
        "seed": args.seed,
        "tolerance": args.tolerance,
        "reduced_dimension": basis.size,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    probabilities = np.full((len(gammas), args.num_pulses, basis.full_size), np.nan)

    # Pulses are evolved in fixed-size chunks so the progress bar advances
    # within each gamma. The last chunk is padded (with the first pulse) to
    # keep a single compiled shape; padded results are discarded.
    chunk_size = min(args.chunk_size, args.num_pulses)
    num_chunks = -(-args.num_pulses // chunk_size)
    padded_size = num_chunks * chunk_size
    padding = np.concatenate(
        [np.arange(args.num_pulses), np.zeros(padded_size - args.num_pulses, int)]
    )
    params_chunks = jax.tree.map(
        lambda a: a[padding].reshape((num_chunks, chunk_size) + a.shape[1:]), params
    )

    progress = tqdm(total=len(gammas) * args.num_pulses, unit="pulse")
    for index, gamma in enumerate(gammas):
        progress.set_description(f"gamma = {gamma:.2e} /us ({index + 1}/{len(gammas)})")
        jump_ops = [jnp.sqrt(gamma / (2.0 * energy_scale)) * z_total]
        evolve_batch = jax.jit(
            jax.vmap(
                lambda p, jump_ops=jump_ops: lindblad_evolve_state(
                    p, h_interaction, controls, jump_ops, initial_state, method
                )
            )
        )

        gamma_probabilities = []
        for chunk in range(num_chunks):
            chunk_params = jax.tree.map(lambda a, chunk=chunk: a[chunk], params_chunks)
            rho_final = evolve_batch(chunk_params)
            gamma_probabilities.append(
                np.asarray(full_born_probabilities(basis, rho_final))
            )
            progress.update(min(chunk_size, args.num_pulses - chunk * chunk_size))
        probabilities[index] = np.concatenate(gamma_probabilities)[: args.num_pulses]

        norm_error = np.max(np.abs(probabilities[index].sum(-1) - 1.0))
        progress.write(
            f"gamma = {gamma:9.3e} /us  done  (max |sum p - 1| = {norm_error:.1e})"
        )

        np.savez(
            args.output,
            gammas=gammas,
            completed=np.arange(len(gammas)) <= index,
            probabilities=probabilities,
            probabilities_unitary=probabilities_unitary,
            **metadata,
        )
    progress.close()

    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
