# Python module `_rlt_envs`: vectorised RLTools environments (Pendulum, Acrobot, MountainCar,
# CarTrack, Bottleneck). Built with scripts/build_envs.sh (root CMake, -DWASNN_BUILD_SG_ENVS=ON), which
# reuses the rl_tools_iface target (rl-tools submodule + MountainCar overlay).
# BipedalWalker (Box2D-free port) is not part of wasnn: without SGRL_WITH_BIPEDAL that environment is not registered.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")

find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP)

pybind11_add_module(_rlt_envs rlt_envs.cpp)
target_link_libraries(_rlt_envs PRIVATE rl_tools_iface)
if(OpenMP_CXX_FOUND)
  target_link_libraries(_rlt_envs PRIVATE OpenMP::OpenMP_CXX)
endif()
set_target_properties(_rlt_envs PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../sgrl)
