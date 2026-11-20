#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <QOpenGLFunctions_3_3_Core>
#include <QOpenGLShaderProgram>
#include <QOpenGLWidget>
#include <QPoint>
#include <QVector3D>

#include "core/pose.hpp"
#include "mapping/point_cloud.hpp"

namespace neuroslam::studio {

/// 3D view of the map: one GPU buffer per keyframe cloud (kept in its camera
/// frame and drawn with the keyframe's current pose, so backend corrections
/// move whole clouds without re-uploading), the trajectory, ground truth, loop
/// edges and the camera. Orbit with the left mouse button, pan with the right
/// or middle button, zoom with the wheel, double-click to fit.
class MapView : public QOpenGLWidget, protected QOpenGLFunctions_3_3_Core {
  Q_OBJECT

 public:
  explicit MapView(QWidget* parent = nullptr);
  ~MapView() override;

  void clearMap();
  void addCloud(std::uint64_t keyframe_id, const PointCloud& cloud_cam);
  std::size_t cloudCount() const { return clouds_.size(); }
  void setKeyframePoses(std::unordered_map<std::uint64_t, Pose> poses);
  void setTrajectory(std::vector<Eigen::Vector3f> positions);
  void setGroundTruth(std::vector<Eigen::Vector3f> positions);
  void setLoopEdges(std::vector<std::pair<std::uint64_t, std::uint64_t>> edges);
  void setCurrentPose(std::optional<Pose> pose);
  void setShowClouds(bool show);
  void setShowGroundTruth(bool show);
  void fitView();

 protected:
  void initializeGL() override;
  void paintGL() override;
  void mousePressEvent(QMouseEvent* event) override;
  void mouseMoveEvent(QMouseEvent* event) override;
  void mouseDoubleClickEvent(QMouseEvent* event) override;
  void wheelEvent(QWheelEvent* event) override;

 private:
  struct Vertex {
    float x, y, z;
    std::uint8_t r, g, b, a;
  };
  struct Cloud {
    std::uint64_t id = 0;
    GLuint vao = 0, vbo = 0;
    GLsizei count = 0;
    std::vector<Vertex> pending;  // until uploaded (needs the GL context)
  };

  void releaseGl();
  void drawVertices(const std::vector<Vertex>& vertices, GLenum mode);
  QMatrix4x4 viewMatrix() const;

  bool gl_ok_ = false;
  QOpenGLShaderProgram program_;
  GLuint dynamic_vao_ = 0, dynamic_vbo_ = 0;

  std::vector<Cloud> clouds_;
  std::unordered_map<std::uint64_t, Pose> keyframe_poses_;
  std::vector<Eigen::Vector3f> trajectory_, groundtruth_;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> loop_edges_;
  std::optional<Pose> current_pose_;
  bool show_clouds_ = true;
  bool show_groundtruth_ = true;

  float yaw_ = 0.0f, pitch_ = 0.45f, distance_ = 3.0f;
  QVector3D target_{0.0f, 0.0f, 1.0f};
  QPoint last_mouse_;
};

}  // namespace neuroslam::studio
