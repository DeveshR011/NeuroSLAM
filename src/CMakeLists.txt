# One static library per module. Link dependencies encode the dependency rule
# from docs/ARCHITECTURE.md: everything points toward core.
function(neuroslam_module name)
  add_library(neuroslam_${name} STATIC ${ARGN})
  add_library(neuroslam::${name} ALIAS neuroslam_${name})
  target_include_directories(neuroslam_${name} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
endfunction()

neuroslam_module(core core/camera.cpp core/latency.cpp core/timestamps.cpp)
target_link_libraries(neuroslam_core PUBLIC Eigen3::Eigen opencv_core opencv_calib3d)

neuroslam_module(io io/tum_dataset.cpp io/calibration.cpp)
target_link_libraries(neuroslam_io PUBLIC neuroslam::core PRIVATE opencv_imgcodecs opencv_imgproc)

neuroslam_module(inference inference/onnx_model.cpp)
target_link_libraries(neuroslam_inference PUBLIC onnxruntime)
if(NEUROSLAM_ORT STREQUAL "cuda")
  target_compile_definitions(neuroslam_inference PRIVATE NEUROSLAM_ORT_CUDA
                             NEUROSLAM_CUDA_LIBS_DIR="${NEUROSLAM_CUDA_LIBS_DIR}")
endif()

neuroslam_module(features features/features.cpp features/matcher.cpp features/orb.cpp features/superpoint.cpp features/disk.cpp)
target_link_libraries(neuroslam_features PUBLIC neuroslam::core neuroslam::inference opencv_features2d)

neuroslam_module(depth depth/neural_depth.cpp)
target_link_libraries(neuroslam_depth PUBLIC neuroslam::core neuroslam::inference PRIVATE opencv_imgproc)

neuroslam_module(odometry odometry/pnp.cpp odometry/rgbd_odometry.cpp)
target_link_libraries(neuroslam_odometry PUBLIC neuroslam::core neuroslam::features neuroslam::mapping
  PRIVATE opencv_calib3d)

neuroslam_module(mapping mapping/point_cloud.cpp mapping/registration.cpp)
target_link_libraries(neuroslam_mapping PUBLIC neuroslam::core PRIVATE nanoflann::nanoflann)

neuroslam_module(eval eval/metrics.cpp eval/depth_metrics.cpp)
target_link_libraries(neuroslam_eval PUBLIC neuroslam::core)

neuroslam_module(backend backend/bow.cpp backend/pose_graph.cpp backend/bundle_adjustment.cpp
                 backend/slam_backend.cpp)
target_link_libraries(neuroslam_backend PUBLIC neuroslam::core neuroslam::features neuroslam::odometry
                      PRIVATE Ceres::ceres)

# Owns threads, queues and live input; algorithms are plugged in by the caller.
neuroslam_module(runtime runtime/frame_sources.cpp runtime/pipeline.cpp)
target_link_libraries(neuroslam_runtime PUBLIC neuroslam::io neuroslam::features neuroslam::odometry opencv_videoio
                      PRIVATE opencv_imgproc)
