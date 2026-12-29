cmake_minimum_required(VERSION 3.20)

set(CMAKE_POLICY_DEFAULT_CMP0063 NEW)
set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)

project(
  mjbin
  VERSION 0.2.0
  DESCRIPTION "Standalone Zero-Dependency Static MuJoCo Engine & NDJSON Worker"
  LANGUAGES C CXX
)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

option(MJBIN_STATIC_EXECUTABLE "Link fully static standalone executable" ON)
option(MJBIN_ENABLE_AVX "Enable x86_64 AVX2/FMA SIMD optimizations when supported" OFF)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build all libraries statically" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "Disable dependency tests" FORCE)

if(MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS _CRT_SECURE_NO_DEPRECATE NOMINMAX)
elseif(WIN32)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS _CRT_SECURE_NO_DEPRECATE NOMINMAX)
endif()

include(FetchContent)

# ---------------------------------------------------------------------------
# 1. Pinned MuJoCo 3.3.7 & Core Physics/XML/PNG Dependencies (Zero OpenGL/GPU)
# ---------------------------------------------------------------------------
set(MJBIN_MUJOCO_TAG "3.3.7")
set(MJBIN_DEP_LODEPNG "17d08dd26cac4d63f43af217ebd70318bfb8189c")
set(MJBIN_DEP_TINYXML2 "e6caeae85799003f4ca74ff26ee16a789bc2af48")
set(MJBIN_DEP_TINYOBJLOADER "1421a10d6ed9742f5b2c1766d22faa6cfbc56248")
set(MJBIN_DEP_MARCHINGCUBE "f03a1b3ec29b1d7d865691ca8aea4f1eb2c2873d")
set(MJBIN_DEP_TMD "2cb643de1436e1ba8e2be49b07ec5491ac604457")
set(MJBIN_DEP_CCD "7931e764a19ef6b21b443376c699bbc9c6d4fba8")
set(MJBIN_DEP_QHULL "62ccc56af071eaa478bef6ed41fd7a55d3bb2d80")

macro(mjbin_populate_dep dep_name dep_url)
  string(TOUPPER "${dep_name}" _DEP_UPPER)
  if(DEFINED FETCHCONTENT_SOURCE_DIR_${_DEP_UPPER} AND EXISTS "${FETCHCONTENT_SOURCE_DIR_${_DEP_UPPER}}")
    set(${dep_name}_SOURCE_DIR "${FETCHCONTENT_SOURCE_DIR_${_DEP_UPPER}}")
  else()
    FetchContent_Declare(${dep_name} URL "${dep_url}" DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_GetProperties(${dep_name})
    if(NOT ${dep_name}_POPULATED)
      FetchContent_Populate(${dep_name})
    endif()
  endif()
endmacro()

mjbin_populate_dep(
  mujoco_src
  "https://github.com/google-deepmind/mujoco/archive/refs/tags/${MJBIN_MUJOCO_TAG}.zip"
)
mjbin_populate_dep(
  lodepng
  "https://github.com/lvandeve/lodepng/archive/${MJBIN_DEP_LODEPNG}.zip"
)
mjbin_populate_dep(
  tinyxml2
  "https://github.com/leethomason/tinyxml2/archive/${MJBIN_DEP_TINYXML2}.zip"
)
mjbin_populate_dep(
  tinyobjloader
  "https://github.com/tinyobjloader/tinyobjloader/archive/${MJBIN_DEP_TINYOBJLOADER}.zip"
)
mjbin_populate_dep(
  marchingcubecpp
  "https://github.com/aparis69/MarchingCubeCpp/archive/${MJBIN_DEP_MARCHINGCUBE}.zip"
)
mjbin_populate_dep(
  trianglemeshdistance
  "https://github.com/InteractiveComputerGraphics/TriangleMeshDistance/archive/${MJBIN_DEP_TMD}.zip"
)
mjbin_populate_dep(
  ccd
  "https://github.com/danfis/libccd/archive/${MJBIN_DEP_CCD}.zip"
)
mjbin_populate_dep(
  qhull
  "https://github.com/qhull/qhull/archive/${MJBIN_DEP_QHULL}.zip"
)

# Patch TriangleMeshDistance header warning as official MuJoCo build does
set(_TMD_HDR "${trianglemeshdistance_SOURCE_DIR}/TriangleMeshDistance/include/tmd/TriangleMeshDistance.h")
if(EXISTS "${_TMD_HDR}")
  file(READ "${_TMD_HDR}" _TMD_TXT)
  string(
    REPLACE
    "for (const auto edge_count : edges_count) {"
    "for (const auto& edge_count : edges_count) {"
    _TMD_TXT_PATCHED
    "${_TMD_TXT}"
  )
  if(NOT "${_TMD_TXT}" STREQUAL "${_TMD_TXT_PATCHED}")
    file(WRITE "${_TMD_HDR}" "${_TMD_TXT_PATCHED}")
  endif()
endif()

# Patch MuJoCo engine_util_errmem.c so MinGW-w64 (`_WIN32` without `_MSC_VER`) uses `localtime_s`
set(_MJ_ERRMEM_C "${mujoco_src_SOURCE_DIR}/src/engine/engine_util_errmem.c")
if(EXISTS "${_MJ_ERRMEM_C}")
  file(READ "${_MJ_ERRMEM_C}" _MJ_ERRMEM_TXT)
  string(
    REPLACE
    "#elif _MSC_VER"
    "#elif defined(_MSC_VER) || defined(_WIN32)"
    _MJ_ERRMEM_PATCHED
    "${_MJ_ERRMEM_TXT}"
  )
  if(NOT "${_MJ_ERRMEM_TXT}" STREQUAL "${_MJ_ERRMEM_PATCHED}")
    file(WRITE "${_MJ_ERRMEM_C}" "${_MJ_ERRMEM_PATCHED}")
  endif()
endif()

# ---------------------------------------------------------------------------
# 2. Pure Static Dependency Targets (lodepng, tinyxml2, tinyobjloader, ccd, qhull_r)
# ---------------------------------------------------------------------------
add_library(mjbin_lodepng STATIC "${lodepng_SOURCE_DIR}/lodepng.cpp")
target_include_directories(mjbin_lodepng PUBLIC "${lodepng_SOURCE_DIR}")

add_library(mjbin_tinyxml2 STATIC "${tinyxml2_SOURCE_DIR}/tinyxml2.cpp")
target_include_directories(mjbin_tinyxml2 PUBLIC "${tinyxml2_SOURCE_DIR}")

add_library(mjbin_tinyobjloader INTERFACE)
target_include_directories(mjbin_tinyobjloader INTERFACE "${tinyobjloader_SOURCE_DIR}")

# Generate ccd/config.h with double precision directly so ancient CMake files aren't needed
set(_CCD_GEN_INC "${CMAKE_CURRENT_BINARY_DIR}/generated/ccd_include")
file(MAKE_DIRECTORY "${_CCD_GEN_INC}/ccd")
file(WRITE "${_CCD_GEN_INC}/ccd/config.h" "#ifndef __CCD_CONFIG_H__\n#define __CCD_CONFIG_H__\n#define CCD_DOUBLE\n#endif\n")

file(GLOB _CCD_SRCS CONFIGURE_DEPENDS "${ccd_SOURCE_DIR}/src/*.c")
list(FILTER _CCD_SRCS EXCLUDE REGEX "testsuites")
add_library(mjbin_ccd STATIC ${_CCD_SRCS})
target_compile_definitions(mjbin_ccd PUBLIC CCD_STATIC_DEFINE)
target_include_directories(
  mjbin_ccd
  PUBLIC "${_CCD_GEN_INC}" "${ccd_SOURCE_DIR}/src"
)

file(GLOB _QHULL_R_SRCS CONFIGURE_DEPENDS "${qhull_SOURCE_DIR}/src/libqhull_r/*.c")
add_library(mjbin_qhull_r STATIC ${_QHULL_R_SRCS})
target_include_directories(
  mjbin_qhull_r
  PUBLIC "${qhull_SOURCE_DIR}/src" "${qhull_SOURCE_DIR}/src/libqhull_r"
)

# ---------------------------------------------------------------------------
# 3. Headless Static MuJoCo 3.3.7 Core Library (`MJ_STATIC`, Zero OpenGL/Windowing)
# ---------------------------------------------------------------------------
file(
  GLOB _MJ_ENGINE_SRCS
  CONFIGURE_DEPENDS
  "${mujoco_src_SOURCE_DIR}/src/engine/*.c"
  "${mujoco_src_SOURCE_DIR}/src/engine/*.cc"
)
file(
  GLOB _MJ_USER_SRCS
  CONFIGURE_DEPENDS
  "${mujoco_src_SOURCE_DIR}/src/user/*.c"
  "${mujoco_src_SOURCE_DIR}/src/user/*.cc"
)
file(
  GLOB _MJ_XML_SRCS
  CONFIGURE_DEPENDS
  "${mujoco_src_SOURCE_DIR}/src/xml/*.c"
  "${mujoco_src_SOURCE_DIR}/src/xml/*.cc"
)
file(
  GLOB _MJ_THREAD_SRCS
  CONFIGURE_DEPENDS
  "${mujoco_src_SOURCE_DIR}/src/thread/*.c"
  "${mujoco_src_SOURCE_DIR}/src/thread/*.cc"
)
file(
  GLOB _MJ_UI_SRCS
  CONFIGURE_DEPENDS
  "${mujoco_src_SOURCE_DIR}/src/ui/*.c"
)

add_library(
  mujoco_core_static
  STATIC
  ${_MJ_ENGINE_SRCS}
  ${_MJ_USER_SRCS}
  ${_MJ_XML_SRCS}
  ${_MJ_THREAD_SRCS}
  ${_MJ_UI_SRCS}
)
target_compile_definitions(
  mujoco_core_static
  PUBLIC MJ_STATIC
  PRIVATE _GNU_SOURCE _POSIX_C_SOURCE=200809L CCD_STATIC_DEFINE MC_IMPLEM_ENABLE MUJOCO_TINYOBJLOADER_IMPL
)
if(MJBIN_ENABLE_AVX)
  target_compile_definitions(mujoco_core_static PUBLIC mjUSEPLATFORMSIMD)
  if(MSVC)
    target_compile_options(mujoco_core_static PRIVATE /arch:AVX2)
  else()
    target_compile_options(mujoco_core_static PRIVATE -mavx2 -mfma)
  endif()
endif()
if(NOT MSVC)
  target_compile_options(
    mujoco_core_static
    PRIVATE -O3 -ffunction-sections -fdata-sections -Wno-unknown-pragmas -Wno-unused-function
  )
endif()
target_include_directories(
  mujoco_core_static
  PUBLIC "${mujoco_src_SOURCE_DIR}/include"
  PRIVATE "${mujoco_src_SOURCE_DIR}/src"
          "${marchingcubecpp_SOURCE_DIR}"
          "${trianglemeshdistance_SOURCE_DIR}"
)
target_link_libraries(
  mujoco_core_static
  PUBLIC mjbin_ccd mjbin_lodepng mjbin_qhull_r mjbin_tinyxml2 mjbin_tinyobjloader
)

find_package(Threads REQUIRED)
target_link_libraries(mujoco_core_static PUBLIC Threads::Threads)
if(UNIX AND NOT APPLE)
  target_link_libraries(mujoco_core_static PUBLIC m)
endif()

# ---------------------------------------------------------------------------
# 4. Standalone `mjbin` Single-File Executable
# ---------------------------------------------------------------------------
add_executable(
  mjbin
  src/main.cpp
  src/vfs_loader.cpp
  src/ops_verify.cpp
  src/ops_settle.cpp
  src/ops_step.cpp
  src/ops_lift.cpp
  src/ops_randomize.cpp
  src/ops_spatial.cpp
  src/cpu_raster.cpp
)
set_target_properties(
  mjbin
  PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF
)
target_include_directories(
  mjbin
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
)
target_link_libraries(mjbin PRIVATE mujoco_core_static)

if(NOT MSVC)
  target_compile_options(
    mjbin
    PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -ffunction-sections -fdata-sections
  )
  if(APPLE)
    target_link_options(mjbin PRIVATE -Wl,-dead_strip)
  else()
    target_link_options(mjbin PRIVATE -Wl,--gc-sections -s)
  endif()
endif()

if(MJBIN_STATIC_EXECUTABLE)
  if(UNIX AND NOT APPLE)
    target_link_options(mjbin PRIVATE -static)
  elseif(WIN32 AND NOT MSVC)
    target_link_options(mjbin PRIVATE -static)
  endif()
endif()
