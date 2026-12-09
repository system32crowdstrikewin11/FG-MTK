cmake_minimum_required(VERSION 3.22.1)
project(fgmtk_jni LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories("${CMAKE_CURRENT_SOURCE_DIR}/../../../../core/include")

add_library(fgmtk_jni SHARED fgmtk_jni.cpp)
target_link_options(fgmtk_jni PRIVATE "-Wl,-z,max-page-size=16384")
target_link_libraries(fgmtk_jni android log)
