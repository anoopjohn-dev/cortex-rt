cmake_minimum_required(VERSION 3.22)
project(cortex_rt CXX)
set(CMAKE_CXX_STANDARD 17)

option(TARGET_MCU   "Target MCU family (STM32H7|ESP32S3|RISCV)" "STM32H7")
option(ENABLE_SIMD  "Enable SIMD/CMSIS-NN kernels"              ON)

add_library(cortex_rt STATIC src/engine.cpp)
target_include_directories(cortex_rt PUBLIC include)

if(ENABLE_SIMD AND TARGET_MCU STREQUAL "STM32H7")
    target_compile_options(cortex_rt PRIVATE -mfpu=fpv5-d16 -mfloat-abi=hard)
    target_compile_definitions(cortex_rt PRIVATE CORTEX_USE_CMSIS_NN=1)
endif()

add_executable(kws_demo examples/kws_demo.cpp)
target_link_libraries(kws_demo cortex_rt)
