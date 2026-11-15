# Repository Guidelines

## Project Structure & Module Organization

This repository is a gravitational N-body simulation project. The current reference implementation is `python/sequential/direct_force.py`. Planned implementations live under `python/multiprocessing/`, `c/src/` with public headers in `c/include/`, `cuda/`, and `mpi/`. Put automated checks in `tests/`, benchmark scripts and results in `benchmarks/`, and small reusable input examples in `data/demo/`; reserve `data/generated/` for generated datasets. Architecture, work planning, and validation notes belong in `docs/`.

## Build, Test, and Development Commands

There is no project-wide build, dependency manifest, or test runner configured yet. The current Python module can be syntax-checked with `python3 -m py_compile python/sequential/direct_force.py`. Once tests are added, use the selected test runner from the repository root and document its command here. Native implementations should include reproducible build instructions with their compiler and required flags.

## Coding Style & Naming Conventions

Follow the existing Python style: four spaces, `snake_case` for functions and variables, and descriptive names for physical quantities. Preserve the current API defaults (`G=1.0`, `epsilon=0.01`) unless a change is intentional and documented. Keep C/CUDA/MPI source in their designated directories; use `snake_case` for C functions and filenames, and keep declarations in `c/include/`. Add brief comments for non-obvious numerical choices, units, and parallelization assumptions.

## Testing Guidelines

Place tests in `tests/` and name Python test files `test_*.py`. Cover input validation, small deterministic particle configurations, and comparisons against the direct-force implementation when adding an approximate or parallel solver. Record benchmark and validation conditions (such as particle count, seed, `theta`, `epsilon`, and timing method) in the relevant `docs/` file. Do not present unrun checks as passing.

## Commit & Pull Request Guidelines

Recent commits use short conventional prefixes such as `docs:`, `chore:`, and `feat:`. Follow that pattern with an imperative, focused summary (for example, `feat: add direct-force tests`). Pull requests should explain the numerical or performance change, list commands actually run and their results, link related work where applicable, and include plots or screenshots when they clarify simulation output.

## Data and Configuration

Keep generated outputs out of source directories and avoid committing virtual environments, caches, or machine-specific build artifacts. Document any new runtime configuration and ensure examples needed to reproduce a result are checked in under `data/demo/`.
