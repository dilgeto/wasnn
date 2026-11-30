cmake_minimum_required(VERSION 3.16)
project(wasnn VERSION 1.0 LANGUAGES CXX)

# Single entry point for the C++ side of the repository:
#   snn/        spiking-network simulator (libraries + demos + unit tests)
#   wann_snn/   WANN with SNN controllers   (binaries wann_<task>, wann_<task>_eval, ...)
#   wann_ann/   WANN with classical ANNs    (binaries ann_<task>,  ann_<task>_eval, ...)
#   sg/csrc     Python module with the RL environments used by the surrogate-gradient code (optional)
# All executables are written directly to <build dir>/ (the Python scripts call ./build/<binary>).

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

option(WASNN_BUILD_SNN      "Build the SNN simulator libraries and demos"      ON)
option(WASNN_BUILD_WANN_SNN "Build WANN with SNN controllers (wann_snn/)"      ON)
option(WASNN_BUILD_WANN_ANN "Build WANN with classical ANNs (wann_ann/)"       ON)
option(WASNN_BUILD_SG_ENVS  "Build the pybind11 environment module of sg/"     OFF)
option(WASNN_BUILD_TESTS    "Build the unit tests"                             ON)
option(WASNN_ODIN_HW        "Build the ODIN hardware backend (ARM/Linux board only)" OFF)

# ---------------------------------------------------------------------------
# nlohmann/json (header-only): system package, otherwise FetchContent.
#   Arch: pacman -S nlohmann-json     Debian/Ubuntu: apt install nlohmann-json3-dev
# ---------------------------------------------------------------------------
find_package(nlohmann_json 3.2.0 QUIET)
if(NOT nlohmann_json_FOUND)
  message(STATUS "nlohmann_json not found in system, fetching via FetchContent...")
  include(FetchContent)
  FetchContent_Declare(nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG        v3.11.3
    GIT_SHALLOW    TRUE)
  set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
  set(JSON_Install    OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(nlohmann_json)
else()
  message(STATUS "Found system nlohmann_json: ${nlohmann_json_VERSION}")
endif()

find_package(OpenMP REQUIRED)

# ---------------------------------------------------------------------------
# rl-tools (header-only), pinned as a git submodule, plus a small overlay with the
# MountainCar environment that is NOT part of upstream rl-tools.
#   git submodule update --init third_party/rl-tools
# ---------------------------------------------------------------------------
set(RL_TOOLS_INCLUDE_DIR ${CMAKE_SOURCE_DIR}/third_party/rl-tools/include
    CACHE PATH "rl-tools include directory")
set(RL_TOOLS_OVERLAY_DIR ${CMAKE_SOURCE_DIR}/third_party/rl_tools_overlay
    CACHE PATH "overlay with rl_tools/rl/environments/mountain_car")
if(NOT EXISTS ${RL_TOOLS_INCLUDE_DIR}/rl_tools/rl_tools.h)
  message(FATAL_ERROR "rl-tools not found at ${RL_TOOLS_INCLUDE_DIR}.\n"
                      "Run: git submodule update --init third_party/rl-tools   (or pass -DRL_TOOLS_INCLUDE_DIR=...)")
endif()
add_library(rl_tools_iface INTERFACE)
target_include_directories(rl_tools_iface SYSTEM INTERFACE ${RL_TOOLS_INCLUDE_DIR} ${RL_TOOLS_OVERLAY_DIR})

if(WASNN_BUILD_TESTS)
  include(CTest)
  enable_testing()
endif()

if(WASNN_BUILD_SNN)
  add_subdirectory(snn)
endif()
if(WASNN_BUILD_WANN_SNN)
  if(NOT WASNN_BUILD_SNN)
    message(FATAL_ERROR "WASNN_BUILD_WANN_SNN needs WASNN_BUILD_SNN=ON (it links the simulator libraries)")
  endif()
  add_subdirectory(wann_snn)
endif()
if(WASNN_BUILD_WANN_ANN)
  add_subdirectory(wann_ann)
endif()
if(WASNN_BUILD_SG_ENVS)
  add_subdirectory(sg/csrc)
endif()
