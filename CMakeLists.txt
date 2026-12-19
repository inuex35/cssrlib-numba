cmake_minimum_required(VERSION 3.20)
project(cssrlib LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Eigen3 3.4 REQUIRED NO_MODULE)
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

set(CSSRLIB_SOURCES
    # core
    cpp/src/core/geometry.cpp
    cpp/src/core/atmosphere.cpp
    cpp/src/core/orbit.cpp
    cpp/src/core/mlambda.cpp
    # domain
    cpp/src/domain/timescale.cpp
    cpp/src/domain/sat.cpp
    cpp/src/domain/signal.cpp
    cpp/src/domain/coords.cpp
    # models
    cpp/src/models/frames.cpp
    cpp/src/models/tides.cpp
    cpp/src/models/glonass.cpp
    cpp/src/models/bias.cpp
    cpp/src/models/antenna.cpp
    cpp/src/models/precise.cpp
    cpp/src/models/ephemeris.cpp
    # fileio
    cpp/src/fileio/reader.cpp
    cpp/src/fileio/obs.cpp
    cpp/src/fileio/nav.cpp
    cpp/src/fileio/sync.cpp
    # ssr
    cpp/src/ssr/base.cpp
    cpp/src/ssr/mdc.cpp
    cpp/src/ssr/has.cpp
    cpp/src/ssr/bds.cpp
    cpp/src/ssr/pvs.cpp
    # estimation
    cpp/src/estimation/qc.cpp
    cpp/src/estimation/residuals.cpp
    cpp/src/estimation/ambiguity.cpp
    cpp/src/estimation/ekf.cpp
    # engine
    cpp/src/engine/gnssobs.cpp
    cpp/src/engine/rtk.cpp
    cpp/src/engine/ppprtk.cpp
)

add_library(cssrlib_core STATIC ${CSSRLIB_SOURCES})
target_include_directories(cssrlib_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include"
)
target_link_libraries(cssrlib_core PUBLIC Eigen3::Eigen)
target_compile_options(cssrlib_core PRIVATE -O3 -fvisibility=hidden)

pybind11_add_module(_cpp MODULE cpp/bindings/python_bindings.cpp)
target_compile_features(_cpp PRIVATE cxx_std_20)
target_link_libraries(_cpp PRIVATE cssrlib_core)
target_compile_options(_cpp PRIVATE -O3 -fvisibility=hidden)

install(TARGETS _cpp DESTINATION cssrlib)
