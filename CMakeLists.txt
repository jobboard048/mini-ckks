cmake_minimum_required(VERSION 3.20)
project(mini_ckks CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(CKKS_SANITIZE "Build with address and undefined behaviour sanitizers" OFF)
option(CKKS_CUDA "Compile src/gpu for NVIDIA GPUs. Otherwise the CPU emulates one, for testing" OFF)

add_library(ckks
  src/modarith.cpp src/ntt.cpp src/context.cpp src/poly.cpp
  src/encoder.cpp src/sampling.cpp src/scheme.cpp src/keyswitch.cpp
  src/operators.cpp src/serialize.cpp)
target_include_directories(ckks PUBLIC include)
target_compile_options(ckks PUBLIC
  $<$<COMPILE_LANGUAGE:CXX>:-Wall$<SEMICOLON>-Wextra$<SEMICOLON>-Wpedantic$<SEMICOLON>-Wshadow>)
if(CKKS_SANITIZE)
  target_compile_options(ckks PUBLIC -fsanitize=address,undefined -fno-sanitize-recover=all)
  target_link_options(ckks PUBLIC -fsanitize=address,undefined)
endif()

# src/gpu/engine.cu is written so that both compilers accept it.
if(CKKS_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)  # the GPU of this machine; needs CMake 3.24
  endif()
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  enable_language(CUDA)
else()
  set_source_files_properties(src/gpu/engine.cu PROPERTIES
    LANGUAGE CXX COMPILE_OPTIONS "-xc++")
endif()
add_library(ckks_gpu src/gpu/engine.cu)
target_link_libraries(ckks_gpu PUBLIC ckks)

foreach(name demo network)
  add_executable(${name} examples/${name}.cpp)
  target_link_libraries(${name} PRIVATE ckks)
endforeach()

add_executable(gpu_network examples/gpu_network.cpp)
target_link_libraries(gpu_network PRIVATE ckks_gpu)

find_package(Threads REQUIRED)
foreach(name client server)
  add_executable(${name} apps/${name}.cpp)
  target_link_libraries(${name} PRIVATE ckks_gpu Threads::Threads)
endforeach()

add_executable(openfhe_interop tools/openfhe_interop.cpp)
target_link_libraries(openfhe_interop PRIVATE ckks)

enable_testing()
foreach(name modarith ntt encoder sampling scheme keyswitch operators serialize)
  add_executable(test_${name} tests/test_${name}.cpp)
  target_link_libraries(test_${name} PRIVATE ckks)
  add_test(NAME ${name} COMMAND test_${name})
endforeach()
add_executable(test_gpu tests/test_gpu.cpp)
target_link_libraries(test_gpu PRIVATE ckks_gpu)
foreach(part ntt scheme linear mnist)
  add_test(NAME gpu_${part} COMMAND test_gpu ${part})
endforeach()
