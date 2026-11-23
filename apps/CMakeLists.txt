add_library(neuroslam_app_support STATIC app_support.cpp resource_usage.cpp)
target_include_directories(neuroslam_app_support PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(neuroslam_app_support PUBLIC neuroslam::io neuroslam::backend neuroslam::mapping neuroslam::eval)

add_executable(neuroslam_vo neuroslam_vo.cpp)
target_link_libraries(neuroslam_vo PRIVATE
  neuroslam_app_support neuroslam::io neuroslam::features neuroslam::depth neuroslam::odometry neuroslam::mapping
  neuroslam::eval neuroslam::backend)
neuroslam_copy_runtime_dlls(neuroslam_vo)

add_executable(neuroslam_run neuroslam_run.cpp)
target_link_libraries(neuroslam_run PRIVATE
  neuroslam_app_support neuroslam::runtime neuroslam::features neuroslam::depth neuroslam::odometry
  neuroslam::backend)
neuroslam_copy_runtime_dlls(neuroslam_run)

add_executable(neuroslam_vocab neuroslam_vocab.cpp)
target_link_libraries(neuroslam_vocab PRIVATE neuroslam::io neuroslam::features neuroslam::backend)
neuroslam_copy_runtime_dlls(neuroslam_vocab)

add_executable(neuroslam_bench neuroslam_bench.cpp)
target_link_libraries(neuroslam_bench PRIVATE neuroslam_app_support neuroslam::io neuroslam::features neuroslam::depth
  neuroslam::eval)
neuroslam_copy_runtime_dlls(neuroslam_bench)

# The studio's run engine has no Qt, so it is always built and unit-tested.
add_library(neuroslam_studio_engine STATIC studio/session.cpp)
target_include_directories(neuroslam_studio_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/studio)
target_link_libraries(neuroslam_studio_engine PUBLIC
  neuroslam_app_support neuroslam::runtime neuroslam::features neuroslam::depth neuroslam::odometry
  neuroslam::backend neuroslam::mapping neuroslam::eval)

# Perception Studio (Qt 6). Optional: point NEUROSLAM_QT_DIR (or the QT_DIR
# environment variable) at a Qt 6 msvc2022_64 install to build it.
set(NEUROSLAM_QT_DIR "$ENV{QT_DIR}" CACHE PATH "Qt 6 install, e.g. C:/Qt/6.8.3/msvc2022_64")
if(NEUROSLAM_QT_DIR)
  list(APPEND CMAKE_PREFIX_PATH "${NEUROSLAM_QT_DIR}")
endif()
find_package(Qt6 6.5 QUIET COMPONENTS Widgets OpenGL OpenGLWidgets)
if(Qt6_FOUND)
  message(STATUS "Qt ${Qt6_VERSION} found: building neuroslam_studio")
  add_subdirectory(studio)
else()
  message(STATUS "Qt 6 not found: neuroslam_studio is skipped (set NEUROSLAM_QT_DIR)")
endif()
