find_package(GTest CONFIG REQUIRED)

add_executable(neuroslam_tests
  test_core.cpp
  test_io.cpp
  test_features.cpp
  test_odometry.cpp
  test_mapping.cpp
  test_eval.cpp
  test_inference.cpp
  test_backend.cpp
  test_runtime.cpp
  test_studio_session.cpp
)
target_link_libraries(neuroslam_tests PRIVATE
  neuroslam::core neuroslam::io neuroslam::features neuroslam::depth neuroslam::odometry
  neuroslam::mapping neuroslam::eval neuroslam::backend neuroslam::runtime neuroslam_studio_engine
  opencv_calib3d opencv_imgproc
  GTest::gtest_main
)
# Model- and dataset-dependent tests skip themselves when these are absent.
target_compile_definitions(neuroslam_tests PRIVATE
  NEUROSLAM_MODELS_DIR="${PROJECT_SOURCE_DIR}/models"
  NEUROSLAM_DATA_DIR="${PROJECT_SOURCE_DIR}/data"
)
neuroslam_copy_runtime_dlls(neuroslam_tests)

include(GoogleTest)
gtest_discover_tests(neuroslam_tests DISCOVERY_MODE PRE_TEST)
