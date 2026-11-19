add_library(neuroslam_app_support STATIC app_support.cpp)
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
target_link_libraries(neuroslam_bench PRIVATE neuroslam::io neuroslam::features neuroslam::depth)
neuroslam_copy_runtime_dlls(neuroslam_bench)
