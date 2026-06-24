# Quantum Control GRAPE

JAX-based tools for quantum control and GRAPE optimization in Rydberg atom arrays.

This package provides utilities for building atom-array geometries, symmetry-reduced Hilbert spaces, collective operators, Rydberg-style Hamiltonians, pulse parameterizations, state evolution, diagnostics, and optimization loops.

The code is designed for research workflows where one wants to optimize piecewise-constant control pulses of the form

```math
H(t) = H_{\mathrm{int}} - \Delta(t) N + \frac{\Omega(t)}{2} X ,
```

where (H_{\mathrm{int}}) is an interaction Hamiltonian, (N) is the collective number operator, and (X) is the collective transverse drive.

## Features

* Two-dimensional atom-array geometry utilities
* Graph automorphism and symmetry-reduced basis construction
* Collective and two-site operator construction
* Rydberg interaction Hamiltonians
* Piecewise-constant pulse parameterization
* Pulse regularization penalties
* GRAPE-style state evolution
* Optax-based optimization loop
* Optional progress bar with physical, regularization, and total costs
* Diagnostics such as log-infidelity and entanglement entropy
* Random state generation from Haar-like states or random pulse evolution

## Installation

Clone the repository:

```bash
git clone git@github.com:edison651/quantum-control-grapes.git
cd quantum-control-grapes
```

Install in editable mode with `uv`:

```bash
uv sync
```

For development, including notebooks and tests:

```bash
uv sync --dev
```
