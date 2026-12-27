cmake_minimum_required(VERSION 3.20)
project(IGDC_BriansDB VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/W4 /O2)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -O3 -march=native)
endif()

include_directories(include)

# libsais (Apache-2.0): suffix sorting for the whole-input BWT (--text-whole)
add_library(libsais STATIC third_party/libsais/libsais.c)
set_source_files_properties(third_party/libsais/libsais.c PROPERTIES COMPILE_OPTIONS "-w")
link_libraries(libsais)
find_package(Threads REQUIRED)   # live mode codes stripes on several threads
link_libraries(Threads::Threads)

add_executable(igdc
    src/main.cpp
    src/igdc_engine.cpp
)

# Tests: lossless round-trips, media database persistence, search consistency.
enable_testing()
foreach(test_name roundtrip_test media_db_test search_order_test image_test video_test volume_test)
    add_executable(${test_name} tests/${test_name}.cpp src/igdc_engine.cpp)
    add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()

# Lossless video benchmark on raw YUV 4:2:0 files: video_bench file.yuv width height frames
add_executable(video_bench tests/video_bench.cpp src/igdc_engine.cpp)

# SQL Engine unit test
file(GLOB IGDC_NON_MAIN_SOURCES CONFIGURE_DEPENDS "src/*.cpp")
list(FILTER IGDC_NON_MAIN_SOURCES EXCLUDE REGEX "main\\.cpp$")
add_executable(test_sql_engine tests/test_sql_engine.cpp ${IGDC_NON_MAIN_SOURCES} third_party/libsais/libsais.c)
target_include_directories(test_sql_engine PRIVATE include third_party/libsais)
