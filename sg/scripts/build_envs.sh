#!/bin/bash
# Compila sgrl/_rlt_envs*.so con el CMake raíz de wasnn (solo este objetivo).
#   PYTHON   intérprete del venv de sg/ (def. python); su versión fija la extensión .so
#   BUILD    directorio de compilación (def. <raíz>/build_sg)
# Requiere pybind11 en ese intérprete y el submódulo third_party/rl-tools inicializado.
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
