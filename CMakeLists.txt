cmake_minimum_required(VERSION 3.19)

project(CFD_solver LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(PYBIND11_FINDPYTHON ON)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

# Locate pybind11 in the selected Python environment
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
)

find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_mesh_backend
    mesh/cpp/bindings.cpp
    mesh/cpp/geometry.cpp
    mesh/cpp/geometry.hpp
    mesh/cpp/topology.cpp
    mesh/cpp/topology.hpp
    mesh/cpp/quality.cpp
    mesh/cpp/quality.hpp
    mesh/cpp/validation.hpp
    mesh/cpp/geometry_kernels.hpp
    mathematics/vectors.hpp
    mathematics/precision.hpp
    mathematics/predicates.hpp
)

target_include_directories(_mesh_backend PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

# Preserve error-free floating-point transformations.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(_mesh_backend PRIVATE
        -fno-fast-math
        -ffp-contract=off
    )
elseif(MSVC)
    target_compile_options(_mesh_backend PRIVATE
        /fp:strict
    )
endif()

set_target_properties(_mesh_backend PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/mesh"
)