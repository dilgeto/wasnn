#!/bin/bash
# Builds sgrl/_rlt_envs*.so with wasnn's root CMake (only this target).
#   PYTHON   interpreter of sg/'s venv (default python); its version fixes the .so extension
#   BUILD    build directory (default <root>/build_sg)
# Requires pybind11 in that interpreter and the third_party/rl-tools submodule initialised.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PYTHON:-python}"
BUILD="${BUILD:-$ROOT/build_sg}"

cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DWASNN_BUILD_SNN=OFF -DWASNN_BUILD_WANN_SNN=OFF -DWASNN_BUILD_WANN_ANN=OFF -DWASNN_BUILD_TESTS=OFF \
  -DWASNN_BUILD_SG_ENVS=ON \
  -Dpybind11_DIR="$($PY -m pybind11 --cmakedir)" \
  -DPYTHON_EXECUTABLE="$($PY -c 'import sys;print(sys.executable)')" \
  -DPython_EXECUTABLE="$($PY -c 'import sys;print(sys.executable)')"
cmake --build "$BUILD" --target _rlt_envs -j"$(nproc)"
