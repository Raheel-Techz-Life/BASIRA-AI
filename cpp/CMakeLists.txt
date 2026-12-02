cmake_minimum_required(VERSION 3.15)
project(basira_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(basira src/main.cpp)

# Built unoptimized on purpose: -O1/-O2 crashed intermittently during
# development (one cause found and fixed -- a strict-aliasing violation
# in the JSON parser -- but a second, intermittent crash could not be
# root-caused within this project's deadline; see README.md "Build").
# -O0 is the only configuration verified stable across repeated runs.
target_compile_options(basira PRIVATE
  $<$<CXX_COMPILER_ID:GNU>:-O0 -Wall>
  $<$<CXX_COMPILER_ID:Clang>:-O0 -Wall>
  $<$<CXX_COMPILER_ID:MSVC>:/Od>
)
