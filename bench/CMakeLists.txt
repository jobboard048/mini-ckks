# The benchmarks of OpenFHE and FIDESlib. See install_libraries.sh.
#
# cmake -S bench -B build/bench -DCMAKE_PREFIX_PATH=<where they are installed>
cmake_minimum_required(VERSION 3.25)
project(mini_ckks_bench CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# For the shape of the matrix products.
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/.. mini-ckks EXCLUDE_FROM_ALL)

find_package(OpenFHE CONFIG REQUIRED)
find_package(fideslib CONFIG REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)
separate_arguments(openfhe_flags UNIX_COMMAND "${OpenFHE_CXX_FLAGS}")
separate_arguments(openfhe_link_flags UNIX_COMMAND "${OpenFHE_EXE_LINKER_FLAGS}")

foreach(name openfhe fideslib)
  add_executable(bench_${name} library.cpp)
  target_link_libraries(bench_${name} PRIVATE ckks)
  target_compile_options(bench_${name} PRIVATE ${openfhe_flags})
  target_include_directories(bench_${name} SYSTEM PRIVATE ${OpenFHE_INCLUDE}
    ${OpenFHE_INCLUDE}/third-party/include ${OpenFHE_INCLUDE}/core
    ${OpenFHE_INCLUDE}/pke ${OpenFHE_INCLUDE}/binfhe)
endforeach()

target_link_directories(bench_openfhe PRIVATE ${OpenFHE_LIBDIR})
target_link_libraries(bench_openfhe PRIVATE ${OpenFHE_SHARED_LIBRARIES} ${openfhe_link_flags})
target_compile_definitions(bench_fideslib PRIVATE FIDESLIB)
target_link_libraries(bench_fideslib PRIVATE fideslib::fideslib OpenMP::OpenMP_CXX)
