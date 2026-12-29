cmake_minimum_required(VERSION 3.20)
project(mini_ckks CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(CKKS_SANITIZE "Build with address and undefined behaviour sanitizers" OFF)

add_library(ckks
  src/modarith.cpp src/ntt.cpp src/context.cpp src/poly.cpp
  src/encoder.cpp src/sampling.cpp src/scheme.cpp src/keyswitch.cpp
  src/operators.cpp src/serialize.cpp)
target_include_directories(ckks PUBLIC include)
target_compile_options(ckks PUBLIC -Wall -Wextra -Wpedantic -Wshadow)
if(CKKS_SANITIZE)
  target_compile_options(ckks PUBLIC -fsanitize=address,undefined -fno-sanitize-recover=all)
  target_link_options(ckks PUBLIC -fsanitize=address,undefined)
endif()

foreach(name demo network)
  add_executable(${name} examples/${name}.cpp)
  target_link_libraries(${name} PRIVATE ckks)
endforeach()

find_package(Threads REQUIRED)
foreach(name client server)
  add_executable(${name} apps/${name}.cpp)
  target_link_libraries(${name} PRIVATE ckks Threads::Threads)
endforeach()

add_executable(openfhe_interop tools/openfhe_interop.cpp)
target_link_libraries(openfhe_interop PRIVATE ckks)

enable_testing()
foreach(name modarith ntt encoder sampling scheme keyswitch operators serialize)
  add_executable(test_${name} tests/test_${name}.cpp)
  target_link_libraries(test_${name} PRIVATE ckks)
  add_test(NAME ${name} COMMAND test_${name})
endforeach()
