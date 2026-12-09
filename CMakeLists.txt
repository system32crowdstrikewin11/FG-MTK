cmake_minimum_required(VERSION 3.22)
project(FGMTK LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Used by Android NDK / GitHub Actions CI when building the APK + daemon
add_library(fgmtk_headers INTERFACE)
target_include_directories(fgmtk_headers INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/core/include")
target_compile_options(fgmtk_headers INTERFACE -O3 -Wall -Wextra)
