cmake_minimum_required(VERSION 3.16)
project(leo_adcs_sim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
  add_compile_options(/W4 /permissive- /EHsc)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
else()
  add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion)
endif()

# Flight software: no truth models, no <random>, no I/O.
add_library(adcs_fsw STATIC
  src/env.cpp
  src/fsw/mekf.cpp
  src/fsw/control.cpp
  src/fsw/fsw.cpp)
target_include_directories(adcs_fsw PUBLIC include)

# Truth models and the scenario driver.
add_library(adcs_sim_core STATIC
  src/dynamics.cpp
  src/sensors.cpp
  src/scenario.cpp)
target_link_libraries(adcs_sim_core PUBLIC adcs_fsw)

add_executable(adcs_sim src/main.cpp)
target_link_libraries(adcs_sim PRIVATE adcs_sim_core)

include(CTest)
if(BUILD_TESTING)
  add_executable(adcs_tests tests/test_main.cpp)
  target_link_libraries(adcs_tests PRIVATE adcs_sim_core)
  add_test(NAME adcs_tests COMMAND adcs_tests)
endif()
