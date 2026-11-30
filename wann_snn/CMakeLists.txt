# WANN with SNN controllers. Part of the wasnn build (see ../CMakeLists.txt).
# Binaries keep the names the Python pipeline calls (./build/wann_car, ./build/wann_eval_weights_car, ...).
#
# One task per executable: each Snn<Task>Task.cpp instantiates non-inline rl-tools symbols, so two
# tasks linked into the same binary give "multiple definition" errors. Tools that must work for
# several tasks (eval_weights, replay_weights, noise) are therefore compiled once per task with a
# -DEVAL_TASK_* / -DNOISE_TASK_* switch.

# Core algorithm (no environment, no simulator)
add_library(wann_snn_lib STATIC
  src/Ind.cpp
  src/NsgaSort.cpp
  src/Wann.cpp
  src/DataGatherer.cpp
  src/GenomeIO.cpp
)
target_include_directories(wann_snn_lib PUBLIC include)
target_link_libraries(wann_snn_lib PUBLIC nlohmann_json::nlohmann_json OpenMP::OpenMP_CXX)
target_compile_options(wann_snn_lib PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic>)

# Simulator + environments, for everything that runs an SNN
add_library(wann_snn_sim INTERFACE)
target_link_libraries(wann_snn_sim INTERFACE wann_snn_lib snn_engine snn_encoding snn_core rl_tools_iface OpenMP::OpenMP_CXX)

# wann_snn_exe(<binary> <sources...> [DEFS <macros...>])
function(wann_snn_exe NAME)
  cmake_parse_arguments(A "" "" "SOURCES;DEFS" ${ARGN})
  add_executable(${NAME} ${A_SOURCES})
  target_link_libraries(${NAME} PRIVATE wann_snn_sim)
  if(A_DEFS)
    target_compile_definitions(${NAME} PRIVATE ${A_DEFS})
  endif()
endfunction()

# Training / evaluation per task: key | SnnXxxTask source
set(WANN_SNN_TASKS acrobot car disc_mc)
set(TASK_SRC_acrobot src/SnnAcrobotTask.cpp)
set(TASK_SRC_car     src/SnnCarTask.cpp)
set(TASK_SRC_disc_mc src/SnnDiscMCTask.cpp)

# Generic algorithm entry point (no SNN)
add_executable(wann_train apps/train/main.cpp)
target_link_libraries(wann_train PRIVATE wann_snn_lib)

foreach(T ${WANN_SNN_TASKS})
  string(TOUPPER ${T} TU)
  wann_snn_exe(wann_${T}      SOURCES apps/train/main_${T}.cpp      ${TASK_SRC_${T}})
  wann_snn_exe(wann_${T}_eval SOURCES apps/eval/main_eval_${T}.cpp  ${TASK_SRC_${T}})
  # Sweep of the shared weights over a list of seeds, and one-episode trajectory export
  wann_snn_exe(wann_eval_weights_${T}   SOURCES apps/eval/main_eval_weights.cpp   ${TASK_SRC_${T}} DEFS EVAL_TASK_${TU})
  wann_snn_exe(wann_replay_weights_${T} SOURCES apps/eval/main_replay_weights.cpp ${TASK_SRC_${T}} DEFS EVAL_TASK_${TU})
  # Memristor-noise robustness of a saved network (evaluation only)
  if(T STREQUAL "car")
    wann_snn_exe(wann_car_noise SOURCES apps/noise/main_car_noise.cpp ${TASK_SRC_${T}})
  else()
    wann_snn_exe(wann_${T}_noise SOURCES apps/noise/main_car_noise.cpp ${TASK_SRC_${T}} DEFS NOISE_TASK_${TU})
  endif()
endforeach()

# Racing-car trajectory export for the best network of a run
wann_snn_exe(wann_car_replay SOURCES apps/eval/main_replay.cpp src/SnnCarTask.cpp)

# Acrobot with the pre-2026-11-23 shared-weight table {0.5,1,1.5,2,2.5,3}: replays old Acrobot networks.
wann_snn_exe(wann_replay_weights_acrobot_legacy
  SOURCES apps/eval/main_replay_weights.cpp src/SnnAcrobotTask.cpp
  DEFS EVAL_TASK_ACROBOT WANN_ACROBOT_LEGACY_WEIGHTS)

# Samples the memristor noise models (mean/sd per weight) to compare them with aihwkit. Header only.
add_executable(memnoise_stats apps/noise/memnoise_stats.cpp)
target_include_directories(memnoise_stats PRIVATE include)

# ---------------------------------------------------------------------------
# ODIN neuromorphic core
# ---------------------------------------------------------------------------
# Converts a trained car network (.out/.wi) into an ODIN configuration. Only needs the NeuronType
# enum from the simulator headers: runs on the development machine.
add_executable(wann_car_odin_export apps/odin/main_odin_export.cpp hw/OdinExport.cpp)
target_include_directories(wann_car_odin_export PRIVATE include ${CMAKE_SOURCE_DIR}/snn/include)
target_link_libraries(wann_car_odin_export PRIVATE wann_snn_lib)

# Runs car episodes on the real ODIN core (ZCU104/PYNQ, /dev/mem). Only meaningful on the board,
# so it is behind -DWASNN_ODIN_HW=ON. Run apps/odin/odin_bootstrap.py first (see hw/README.md).
if(WASNN_ODIN_HW)
  wann_snn_exe(wann_car_odin_eval SOURCES
    apps/odin/main_car_odin_eval.cpp
    hw/SnnCarOdinTask.cpp
    hw/OdinExport.cpp
    hw/OdinDriver.cpp
    hw/OdinNetwork.cpp)
endif()
