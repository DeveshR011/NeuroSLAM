add_executable(neuroslam_vo neuroslam_vo.cpp)
target_link_libraries(neuroslam_vo PRIVATE
  neuroslam::io neuroslam::features neuroslam::depth neuroslam::odometry neuroslam::mapping neuroslam::eval)
neuroslam_copy_runtime_dlls(neuroslam_vo)

add_executable(neuroslam_bench neuroslam_bench.cpp)
target_link_libraries(neuroslam_bench PRIVATE neuroslam::io neuroslam::features neuroslam::depth)
neuroslam_copy_runtime_dlls(neuroslam_bench)
