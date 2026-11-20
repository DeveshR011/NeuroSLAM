set(CMAKE_AUTOMOC ON)

add_executable(neuroslam_studio WIN32
  main.cpp
  main_window.cpp main_window.hpp
  map_view.cpp map_view.hpp
  system_monitor.cpp system_monitor.hpp
  widgets.cpp widgets.hpp)
target_link_libraries(neuroslam_studio PRIVATE
  neuroslam_studio_engine Qt6::Widgets Qt6::OpenGL Qt6::OpenGLWidgets)
neuroslam_copy_runtime_dlls(neuroslam_studio)

# Copy the Qt DLLs and plugins next to the executable.
find_program(NEUROSLAM_WINDEPLOYQT windeployqt HINTS "${QT6_INSTALL_PREFIX}/${QT6_INSTALL_BINS}" NO_DEFAULT_PATH)
if(NEUROSLAM_WINDEPLOYQT)
  add_custom_command(TARGET neuroslam_studio POST_BUILD
    COMMAND "${NEUROSLAM_WINDEPLOYQT}" --no-translations --no-system-d3d-compiler --no-opengl-sw --no-compiler-runtime
            --verbose 0 "$<TARGET_FILE:neuroslam_studio>")
endif()
