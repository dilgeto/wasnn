# Spiking-network simulator: core (neurons, synapses, network), encoders, decoders.
# Part of the wasnn build (see ../CMakeLists.txt); the simulator's own flags are kept
# exactly as in the original standalone project (-O3 -march=native in Release).

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra")
if(CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=armv8-a+crc")
else()
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")
endif()
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")

find_package(CLI11 CONFIG)

# Core
add_library(snn_core
    src/core/neuron.cpp
    src/core/network.cpp
)
target_include_directories(snn_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Encoders
add_library(snn_encoding
    src/encoding/encoder.cpp
    src/encoding/poissonEncoder.cpp
    src/encoding/rateEncoder.cpp
    src/encoding/rlEncoder.cpp
    src/encoding/ttfsEncoder.cpp
)
target_include_directories(snn_encoding PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Engine + decoders
add_library(snn_engine
    src/core/simulator.cpp
    src/decoding/decoder.cpp
)
target_include_directories(snn_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(snn_engine PUBLIC snn_core snn_encoding OpenMP::OpenMP_CXX)

# Command-line demos (need CLI11)
if(CLI11_FOUND)
  add_executable(snn_simulator src/core/main.cpp)
  target_link_libraries(snn_simulator PRIVATE snn_engine CLI11::CLI11)

  # Direct current injection into single neurons (firing-pattern figure)
  add_executable(snn_current_injection src/core/current_injection_main.cpp)
  target_link_libraries(snn_current_injection PRIVATE snn_core CLI11::CLI11)
else()
  message(WARNING "CLI11 not found: snn_simulator and snn_current_injection are not built")
endif()

# Unit tests (Catch2 >= 3). Skipped, with a warning, if Catch2 3 is not installed.
if(WASNN_BUILD_TESTS)
  find_package(Catch2 3 QUIET)
  if(Catch2_FOUND)
    add_executable(snn_tests
        tests/networkTests.cpp
        tests/neuronTests.cpp
        tests/izhikevichTests.cpp
    )
    target_link_libraries(snn_tests PRIVATE snn_core Catch2::Catch2WithMain)
    include(Catch)
    catch_discover_tests(snn_tests)
  else()
    message(WARNING "Catch2 >= 3 not found: snn_tests is not built")
  endif()
endif()
