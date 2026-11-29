cmake_minimum_required(VERSION 3.18...4.0)
project(cellsight LANGUAGES CXX)

include(FetchContent)

option(CELLSIGHT_BUILD_PYTHON "Build pybind11 module" ON)
option(CELLSIGHT_BUILD_TESTS "Build tests" OFF)
option(CELLSIGHT_ENABLE_SANITIZERS "Enable ASan+UBSan" OFF)

# Fetch Eigen 3.4.0 (header-only linear algebra).
FetchContent_Declare(
    Eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG 3.4.0
    GIT_SHALLOW TRUE
)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(Eigen)

# Treat Eigen headers as SYSTEM includes so third-party warnings do not mask ours.
get_target_property(_eigen_target Eigen3::Eigen ALIASED_TARGET)
if(NOT _eigen_target)
    set(_eigen_target Eigen3::Eigen)
endif()
get_target_property(_eigen_inc ${_eigen_target} INTERFACE_INCLUDE_DIRECTORIES)
if(_eigen_inc)
    set_target_properties(${_eigen_target} PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_eigen_inc}")
endif()

if(CELLSIGHT_BUILD_TESTS)
    FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG v3.5.2
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(Catch2)
    enable_testing()
endif()

# Core C++17 static library.
add_library(cellsight_core STATIC
    cpp/src/lut2d.cpp
    cpp/src/ecm.cpp
    cpp/src/simulate.cpp
    cpp/src/ekf.cpp
)
target_include_directories(cellsight_core PUBLIC cpp/include)
target_link_libraries(cellsight_core PUBLIC Eigen3::Eigen)
target_compile_features(cellsight_core PUBLIC cxx_std_17)
set_target_properties(cellsight_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(MSVC)
    target_compile_options(cellsight_core PRIVATE /W4)
else()
    target_compile_options(cellsight_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(CELLSIGHT_BUILD_TESTS)
    # Define PUBLICly so both cellsight_core internals (e.g. ekf.cpp) and tests
    # share one ODR-consistent Eigen malloc check when tests are enabled.
    target_compile_definitions(cellsight_core PUBLIC EIGEN_RUNTIME_NO_MALLOC)
endif()

if(CELLSIGHT_ENABLE_SANITIZERS)
    if(MSVC)
        message(WARNING "CELLSIGHT_ENABLE_SANITIZERS is only configured for GCC/Clang.")
    else()
        target_compile_options(cellsight_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(cellsight_core PUBLIC -fsanitize=address,undefined)
    endif()
endif()

if(CELLSIGHT_BUILD_PYTHON)
    set(PYBIND11_FINDPYTHON ON)
    find_package(pybind11 CONFIG REQUIRED)

    pybind11_add_module(_core bindings/module.cpp)
    target_link_libraries(_core PRIVATE cellsight_core)
    if(MSVC)
        target_compile_options(_core PRIVATE /W4)
    else()
        target_compile_options(_core PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    install(TARGETS _core LIBRARY DESTINATION cellsight COMPONENT python)
endif()

if(CELLSIGHT_BUILD_TESTS)
    add_executable(test_cellsight
        cpp/tests/test_lut2d.cpp
        cpp/tests/test_ecm.cpp
        cpp/tests/test_simulate.cpp
        cpp/tests/test_ekf.cpp
    )
    target_link_libraries(test_cellsight PRIVATE cellsight_core Catch2::Catch2WithMain)
    if(MSVC)
        target_compile_options(test_cellsight PRIVATE /W4)
    else()
        target_compile_options(test_cellsight PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
    include(Catch)
    catch_discover_tests(test_cellsight)
endif()
