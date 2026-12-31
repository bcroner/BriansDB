cmake_minimum_required(VERSION 3.20)
project(IGDC_BriansDB VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Files do not depend on this setting: any build reads what any other wrote.
option(IGDC_NATIVE "Tune for this machine's processor (turn off to share the program)" ON)
if(MSVC)
    add_compile_options(/W4 /EHsc /utf-8)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -O3)
    if(IGDC_NATIVE)
        add_compile_options(-march=native)
    endif()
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

# SQL engine, and the database file (journal, damage, media in SQL)
add_executable(test_sql_engine tests/test_sql_engine.cpp src/igdc_engine.cpp)
add_test(NAME test_sql_engine COMMAND test_sql_engine)
add_executable(database_test tests/database_test.cpp src/igdc_engine.cpp)
add_test(NAME database_test COMMAND database_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data)

# Random SQL compared with SQLite, which comes with Python
add_executable(sql_driver tests/sql_driver.cpp src/igdc_engine.cpp)
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME sql_vs_sqlite COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/sql_vs_sqlite.py $<TARGET_FILE:sql_driver>)
endif()

install(TARGETS igdc RUNTIME DESTINATION bin)
