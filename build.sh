#!/bin/bash
# Builds every C++ target of the repository into ./build (binaries are written directly there).
#   ./build.sh            Release (default)
#   ./build.sh Debug
# Extra CMake options can be passed through CMAKE_ARGS, e.g.
#   CMAKE_ARGS="-DWASNN_ODIN_HW=ON" ./build.sh          (ODIN hardware backend, on the board only)
# JOBS=N limits the parallel compile jobs (default: all cores).
set -euo pipefail
cd "$(dirname "$0")"
TYPE="${1:-Release}"
[ -f third_party/rl-tools/include/rl_tools/rl_tools.h ] || git submodule update --init third_party/rl-tools
cmake -S . -B build -DCMAKE_BUILD_TYPE="$TYPE" ${CMAKE_ARGS:-}
cmake --build build -j"${JOBS:-$(nproc)}"
