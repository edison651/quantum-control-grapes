# Repository instructions for Codex

This is a Python/JAX research package for quantum optimal control with GRAPE-style algorithms.

## Goals

- Keep the code readable and suitable for a public GitHub portfolio.
- Preserve numerical behavior unless explicitly asked to change it.
- Do not change physics conventions silently.
- Prefer simple functions first; introduce classes only after the functional API is stable.
- Keep setup/graph code separate from JAX-jitted numerical kernels.

## Project structure

Use this layout:

- `src/quantum_control_grapes/lattice.py`
- `src/quantum_control_grapes/symmetries.py`
- `src/quantum_control_grapes/basis.py`
- `src/quantum_control_grapes/operators.py`
- `src/quantum_control_grapes/hamiltonians.py`
- `src/quantum_control_grapes/pulses.py`
- `src/quantum_control_grapes/dynamics.py`
- `src/quantum_control_grapes/objectives.py`
- `src/quantum_control_grapes/optimization.py`
- `src/quantum_control_grapes/plotting.py`

## Style

- Use type hints where natural.
- Add docstrings for public functions.
- Use clear names; avoid abbreviations such as `permus`.
- Avoid hard-coded dtypes unless necessary.
- Preserve input dtype by default when possible.
- Avoid global mutable state.
- Avoid hard-coded paths.
- Do not commit generated data, figures, cache files, or large arrays.

## JAX rules

- Keep JAX functions compatible with `jax.jit` where practical.
- If a function is setup code and not JIT-compatible, say so in the docstring.
- Do not use NetworkX inside JAX-jitted functions.
- Be careful with dynamic output shapes.
- Keep 32-bit/64-bit limitations explicit.

## Testing

Use pytest. Add minimal tests for mathematical invariants:

- lattice coordinate ordering,
- graph edges,
- graph automorphisms,
- permutation action on bitstring integers,
- Hermiticity of Hamiltonians,
- norm preservation under unitary dynamics,
- fidelity normalization,
- finite objective values.

Run before finishing a task:

```bash
uv run pytest
uv run ruff format .
uv run ruff check .