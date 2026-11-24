cmake_minimum_required(VERSION 3.25)
project(NeuroSLAM VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)  # provides BUILD_TESTING (ON by default)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs features2d calib3d videoio)
find_package(Eigen3 CONFIG REQUIRED)
find_package(nanoflann CONFIG REQUIRED)
find_package(Ceres CONFIG REQUIRED)

# ONNX Runtime, downloaded by scripts/fetch_deps.ps1 (see ADR-009 and ADR-021).
# Windows x64 only. One GPU flavour per build: DirectML (default; plus the
# DirectML redistributable) or CUDA (fetch_deps.ps1 -Cuda: the ONNX Runtime
# CUDA package plus NVIDIA's CUDA 12 / cuDNN 9 DLLs; preset msvc-cuda).
set(NEUROSLAM_ORT "directml" CACHE STRING "ONNX Runtime GPU flavour: directml or cuda")
set_property(CACHE NEUROSLAM_ORT PROPERTY STRINGS directml cuda)
if(NEUROSLAM_ORT STREQUAL "directml")
  set(NEUROSLAM_ORT_DIR ${PROJECT_SOURCE_DIR}/third_party/onnxruntime-directml)
  set(NEUROSLAM_DML_DIR ${PROJECT_SOURCE_DIR}/third_party/directml)
  set(NEUROSLAM_ORT_INCLUDE "${NEUROSLAM_ORT_DIR}/build/native/include;${NEUROSLAM_DML_DIR}/include")
  set(NEUROSLAM_ORT_GPU_DLL ${NEUROSLAM_DML_DIR}/bin/x64-win/DirectML.dll)
  set(NEUROSLAM_FETCH "scripts/fetch_deps.ps1")
elseif(NEUROSLAM_ORT STREQUAL "cuda")
  set(NEUROSLAM_ORT_DIR ${PROJECT_SOURCE_DIR}/third_party/onnxruntime-cuda)
  set(NEUROSLAM_ORT_INCLUDE "${NEUROSLAM_ORT_DIR}/buildTransitive/native/include")
  set(NEUROSLAM_ORT_GPU_DLL ${NEUROSLAM_ORT_DIR}/runtimes/win-x64/native/onnxruntime_providers_cuda.dll)
  set(NEUROSLAM_FETCH "scripts/fetch_deps.ps1 -Cuda")
  # NVIDIA's DLLs are found there at run time (onnx_model.cpp), not copied: they are 2 GB.
  set(NEUROSLAM_CUDA_LIBS_DIR ${PROJECT_SOURCE_DIR}/third_party/cuda-wheels/nvidia)
else()
  message(FATAL_ERROR "NEUROSLAM_ORT must be directml or cuda, not '${NEUROSLAM_ORT}'")
endif()
list(GET NEUROSLAM_ORT_INCLUDE 0 _ort_include)
if(NOT EXISTS ${_ort_include}/onnxruntime_cxx_api.h)
  message(FATAL_ERROR "ONNX Runtime (${NEUROSLAM_ORT}) not found. Run: powershell -ExecutionPolicy Bypass -File ${NEUROSLAM_FETCH}")
endif()
set(NEUROSLAM_ORT_BIN ${NEUROSLAM_ORT_DIR}/runtimes/win-x64/native)
add_library(onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime PROPERTIES
  IMPORTED_LOCATION ${NEUROSLAM_ORT_BIN}/onnxruntime.dll
  IMPORTED_IMPLIB ${NEUROSLAM_ORT_BIN}/onnxruntime.lib
  INTERFACE_INCLUDE_DIRECTORIES "${NEUROSLAM_ORT_INCLUDE}")

# Copies the ONNX Runtime DLLs (and DirectML, or the CUDA provider) next to an
# executable. Without the local copy, Windows would load its own older
# System32 onnxruntime.dll.
function(neuroslam_copy_runtime_dlls target)
  add_custom_command(TARGET ${target} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      ${NEUROSLAM_ORT_BIN}/onnxruntime.dll
      ${NEUROSLAM_ORT_BIN}/onnxruntime_providers_shared.dll
      ${NEUROSLAM_ORT_GPU_DLL}
      $<TARGET_FILE_DIR:${target}>)
endfunction()

if(MSVC)
  add_compile_options(/W4 /permissive- /utf-8 /Zc:__cplusplus)
  add_compile_definitions(NOMINMAX _USE_MATH_DEFINES)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_subdirectory(src)
add_subdirectory(apps)

if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
