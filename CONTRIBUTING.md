# Contributing to `pyvista-vector`

Contributions, bug reports, benchmark datasets, and feature requests are welcome! This document explains how to report issues, build the C++17 core and Python bindings locally, run the automated test suites, and submit pull requests.

## Reporting Issues and Requesting Features

- **Bug reports:** Open an issue at <https://github.com/pyvista/pyvista-vector/issues> including a minimal reproducible `PyVista` snippet (using `pyvista.examples` or synthetic meshes), your OS/architecture, Python version, and `pyvista` / `vtk` versions.
- **Feature requests & questions:** Open a GitHub issue describing the target workflow (standalone SVG/PDF, `Matplotlib` figure composition, interactive `Plotter` mode, pure-SMIL animations, or standalone C/C++ / WebAssembly integration).

## Local Development Setup

`pyvista-vector` consists of a zero-dependency C++17 core (`cpp/`, exposing the C89 header `cpp/include/pvvec/pvvec.h`) and a `ctypes`-based Python package (`src/pyvista_vector/`).

### Requirements

- CMake $\ge 3.16$ and a C++17 compiler (`clang++`, `g++`, or MSVC)
- Python $\ge 3.11$ (`uv` recommended)

### Building and Testing the Python Package

```bash
git clone https://github.com/pyvista/pyvista-vector.git
cd pyvista-vector
uv venv
PVVEC_BUILD_CORE=1 uv pip install -e ".[tests,docs]" vtk
.venv/bin/pytest -vv
```

### Building and Testing the Standalone C++17 Core

```bash
cmake -S cpp -B cpp/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DPVVEC_BUILD_SHARED=ON \
  -DPVVEC_BUILD_TOOLS=ON \
  -DPVVEC_BUILD_TESTS=ON
cmake --build cpp/build --config Release --parallel
ctest --test-dir cpp/build --output-on-failure
```

### Linting, Type Checking, and Documentation

Run `pre-commit` (`clang-format`, `ruff`, `mypy`, `codespell`, `prettier`, `taplo`) and build the Sphinx documentation locally before opening a pull request:

```bash
uvx pre-commit run --all-files
PATH="$PWD/.venv/bin:$PATH" make -C doc clean html
```

## Pull Request Guidelines

1. Branch from `main` and keep changes focused on a single bug fix or feature.
2. Any addition or change to `cpp/include/pvvec/pvvec.h` must increment `PVVEC_ABI_VERSION` and keep `src/pyvista_vector/_capi.py` in exact lockstep.
3. Include unit tests maintaining $\ge 90\%$ test coverage across `src/pyvista_vector/`.
4. Follow the [Code of Conduct](CODE_OF_CONDUCT.md) in all project interactions.
