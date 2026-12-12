cmake_minimum_required(VERSION 3.20)
project(cssrlib LANGUAGES CXX VERSION 2.0.0)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(CSSRLIB_BUILD_TESTS "Build unit and integration tests" ON)
option(CSSRLIB_BUILD_EXAMPLES "Build C++ examples" ON)

find_package(Eigen3 3.4 REQUIRED NO_MODULE)

set(CSSRLIB_SOURCES
    # core
    src/core/geometry.cpp
    src/core/atmosphere.cpp
    src/core/orbit.cpp
    src/core/mlambda.cpp
    # domain
    src/domain/timescale.cpp
    src/domain/sat.cpp
    src/domain/signal.cpp
    src/domain/coords.cpp
    # models
    src/models/frames.cpp
    src/models/tides.cpp
    src/models/glonass.cpp
    src/models/bias.cpp
    src/models/antenna.cpp
    src/models/precise.cpp
    src/models/ephemeris.cpp
    # fileio
    src/fileio/reader.cpp
    src/fileio/obs.cpp
    src/fileio/nav.cpp
    src/fileio/sync.cpp
    # ssr
    src/ssr/base.cpp
    src/ssr/mdc.cpp
    src/ssr/has.cpp
    src/ssr/bds.cpp
    src/ssr/pvs.cpp
    # estimation
    src/estimation/qc.cpp
    src/estimation/residuals.cpp
    src/estimation/ambiguity.cpp
    src/estimation/ekf.cpp
    # engine
    src/engine/gnssobs.cpp
    src/engine/rtk.cpp
    src/engine/ppprtk.cpp
)

add_library(cssrlib STATIC ${CSSRLIB_SOURCES})
add_library(cssrlib::cssrlib ALIAS cssrlib)

target_include_directories(cssrlib
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(cssrlib PUBLIC Eigen3::Eigen)

target_compile_options(cssrlib PRIVATE
    -Wall -Wextra -Wpedantic
    $<$<CONFIG:Release>:-O3>
)

if(CSSRLIB_BUILD_TESTS)
    enable_testing()

    function(cssrlib_add_test name source)
        add_executable(${name} ${source})
        target_link_libraries(${name} PRIVATE cssrlib::cssrlib)
        target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_compile_definitions(${name} PRIVATE
            CSSRLIB_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
            CSSRLIB_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data"
        )
        add_test(NAME ${name} COMMAND ${name})
    endfunction()

    cssrlib_add_test(test_core tests/test_core.cpp)
    cssrlib_add_test(test_domain tests/test_domain.cpp)
    cssrlib_add_test(test_models tests/test_models.cpp)
    cssrlib_add_test(test_fileio tests/test_fileio.cpp)
    cssrlib_add_test(test_ssr tests/test_ssr.cpp)
    cssrlib_add_test(test_engine tests/test_engine.cpp)
endif()

if(CSSRLIB_BUILD_EXAMPLES)
    add_executable(rtk_dd_example examples/rtk_dd_example.cpp)
    target_link_libraries(rtk_dd_example PRIVATE cssrlib::cssrlib)
endif()
