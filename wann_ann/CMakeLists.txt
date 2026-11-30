# WANN with classical feed-forward ANNs. Part of the wasnn build (see ../CMakeLists.txt).
# Binary names carry an "ann_" prefix so they do not collide with the SNN ones (wann_<task>).
#
# -march=native lets the compiler contract a*b+c into FMA, which changes floating-point results in
# the last bits, so the same seed would not give the same episode as wann_snn (plain -O3).
# OFF by default for comparability with the SNN runs.
option(WANN_MARCH_NATIVE "Compile wann_ann with -march=native (faster, numerics differ from wann_snn)" OFF)
if(WANN_MARCH_NATIVE)
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -march=native")
else()
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
endif()

# Core WANN algorithm + classical-ANN task base (no environment, no SNN)
add_library(wann_ann_lib STATIC
  src/Ind.cpp
  src/NsgaSort.cpp
  src/Wann.cpp
  src/DataGatherer.cpp
  src/CompiledNet.cpp
  src/AnnTask.cpp)
target_include_directories(wann_ann_lib PUBLIC include)
target_link_libraries(wann_ann_lib PUBLIC nlohmann_json::nlohmann_json OpenMP::OpenMP_CXX)
target_compile_options(wann_ann_lib PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic>)

# One environment per executable: rl-tools has non-inline symbols, so two environments cannot
# share a binary. For each task X:  ann_X_task (static lib), ann_X (train), ann_X_eval, ann_X_eval_weights.
function(add_ann_task NAME CLASS)
  add_library(ann_${NAME}_task STATIC src/Ann${CLASS}Task.cpp)
  target_link_libraries(ann_${NAME}_task PUBLIC wann_ann_lib rl_tools_iface)
  target_compile_options(ann_${NAME}_task PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra>)
  add_executable(ann_${NAME} apps/train/main_${NAME}.cpp)
  target_link_libraries(ann_${NAME} PRIVATE ann_${NAME}_task OpenMP::OpenMP_CXX)
  add_executable(ann_${NAME}_eval apps/eval/main_eval_${NAME}.cpp)
  target_link_libraries(ann_${NAME}_eval PRIVATE ann_${NAME}_task)
  add_executable(ann_${NAME}_eval_weights apps/eval/main_eval_weights_${NAME}.cpp)
  target_link_libraries(ann_${NAME}_eval_weights PRIVATE ann_${NAME}_task)
endfunction()

add_ann_task(car     Car)
add_ann_task(acrobot Acrobot)
add_ann_task(disc_mc DiscMC)

# Tests (no training)
if(WASNN_BUILD_TESTS)
  add_executable(ann_test_forward tests/test_forward.cpp)
  target_link_libraries(ann_test_forward PRIVATE ann_car_task)
  add_test(NAME ann_forward_equivalence COMMAND ann_test_forward)

  add_executable(ann_test_python_equiv tests/test_python_equiv.cpp)
  target_link_libraries(ann_test_python_equiv PRIVATE ann_car_task)
  add_test(NAME ann_python_equivalence
           COMMAND ann_test_python_equiv ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/python_equiv.json)

  add_executable(ann_test_operators tests/test_operators.cpp)
  target_link_libraries(ann_test_operators PRIVATE ann_car_task)
  add_test(NAME ann_operators COMMAND ann_test_operators)

  # Environment-equivalence tools (not tests: they need trajectories recorded by wann_snn; see tests/env/README.md)
  foreach(T car acrobot disc_mc)
    add_executable(ann_env_replay_${T} tests/env/replay_${T}.cpp)
    target_link_libraries(ann_env_replay_${T} PRIVATE ann_${T}_task)
  endforeach()
endif()
