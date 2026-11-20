#include "map_view.hpp"

#include <algorithm>
#include <array>
#include <cmath>

#include <QMatrix4x4>
#include <QMouseEvent>
#include <QPainter>
#include <QWheelEvent>

namespace neuroslam::studio {
namespace {

constexpr const char* kVertexShader = R"(#version 330 core
layout(location = 0) in vec3 position;
layout(location = 1) in vec4 color;
uniform mat4 mvp;
out vec4 v_color;
void main() {
  gl_Position = mvp * vec4(position, 1.0);
  v_color = color;
})";

constexpr const char* kFragmentShader = R"(#version 330 core
in vec4 v_color;
out vec4 fragment;
void main() { fragment = v_color; })";

QMatrix4x4 toQt(const Pose& pose) {
  const Eigen::Matrix4d m = pose.matrix();
  return QMatrix4x4(static_cast<float>(m(0, 0)), static_cast<float>(m(0, 1)), static_cast<float>(m(0, 2)),
                    static_cast<float>(m(0, 3)), static_cast<float>(m(1, 0)), static_cast<float>(m(1, 1)),
                    static_cast<float>(m(1, 2)), static_cast<float>(m(1, 3)), static_cast<float>(m(2, 0)),
                    static_cast<float>(m(2, 1)), static_cast<float>(m(2, 2)), static_cast<float>(m(2, 3)), 0.f, 0.f,
                    0.f, 1.f);
}

/// Camera frustum outline (OpenCV camera: x right, y down, z forward).
template <typename V>
void appendFrustum(std::vector<V>& out, const Pose& T_world_cam, float size, std::array<std::uint8_t, 4> rgba) {
  const Eigen::Vector3d corners_cam[4] = {
      {-0.8 * size, -0.6 * size, size}, {0.8 * size, -0.6 * size, size},
      {0.8 * size, 0.6 * size, size},   {-0.8 * size, 0.6 * size, size}};
  const Eigen::Vector3d o = T_world_cam.translation();
  Eigen::Vector3d c[4];
  for (int i = 0; i < 4; ++i) c[i] = T_world_cam * corners_cam[i];
  auto line = [&](const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    out.push_back({float(a.x()), float(a.y()), float(a.z()), rgba[0], rgba[1], rgba[2], rgba[3]});
    out.push_back({float(b.x()), float(b.y()), float(b.z()), rgba[0], rgba[1], rgba[2], rgba[3]});
  };
  for (int i = 0; i < 4; ++i) {
    line(o, c[i]);
    line(c[i], c[(i + 1) % 4]);
  }
}

}  // namespace

MapView::MapView(QWidget* parent) : QOpenGLWidget(parent) {
  setMinimumSize(320, 240);
  setFocusPolicy(Qt::StrongFocus);
}

MapView::~MapView() {
  makeCurrent();
  releaseGl();
  doneCurrent();
}

void MapView::releaseGl() {
  if (!gl_ok_) return;
  for (Cloud& c : clouds_) {
    if (c.vbo) glDeleteBuffers(1, &c.vbo);
    if (c.vao) glDeleteVertexArrays(1, &c.vao);
    c.vbo = c.vao = 0;
  }
  if (dynamic_vbo_) glDeleteBuffers(1, &dynamic_vbo_);
  if (dynamic_vao_) glDeleteVertexArrays(1, &dynamic_vao_);
  dynamic_vbo_ = dynamic_vao_ = 0;
}

void MapView::clearMap() {
  if (gl_ok_) {
    makeCurrent();
    for (Cloud& c : clouds_) {
      if (c.vbo) glDeleteBuffers(1, &c.vbo);
      if (c.vao) glDeleteVertexArrays(1, &c.vao);
    }
    doneCurrent();
  }
  clouds_.clear();
  keyframe_poses_.clear();
  trajectory_.clear();
  groundtruth_.clear();
  loop_edges_.clear();
  current_pose_.reset();
  update();
}

void MapView::addCloud(std::uint64_t keyframe_id, const PointCloud& cloud_cam) {
  Cloud c;
  c.id = keyframe_id;
  c.pending.reserve(cloud_cam.size());
  for (const ColoredPoint& p : cloud_cam) c.pending.push_back({p.x, p.y, p.z, p.r, p.g, p.b, 255});
  clouds_.push_back(std::move(c));
  update();
}

void MapView::setKeyframePoses(std::unordered_map<std::uint64_t, Pose> poses) {
  keyframe_poses_ = std::move(poses);
  update();
}

void MapView::setTrajectory(std::vector<Eigen::Vector3f> positions) {
  trajectory_ = std::move(positions);
  update();
}

void MapView::setGroundTruth(std::vector<Eigen::Vector3f> positions) {
  groundtruth_ = std::move(positions);
  update();
}

void MapView::setLoopEdges(std::vector<std::pair<std::uint64_t, std::uint64_t>> edges) {
  loop_edges_ = std::move(edges);
  update();
}

void MapView::setCurrentPose(std::optional<Pose> pose) {
  current_pose_ = pose;
  update();
}

void MapView::setShowClouds(bool show) {
  show_clouds_ = show;
  update();
}

void MapView::setShowGroundTruth(bool show) {
  show_groundtruth_ = show;
  update();
}

void MapView::fitView() {
  const std::vector<Eigen::Vector3f>& points = trajectory_.empty() ? groundtruth_ : trajectory_;
  if (points.empty()) {
    target_ = {0.f, 0.f, 1.f};
    distance_ = 3.f;
  } else {
    Eigen::Vector3f lo = points.front(), hi = points.front();
    for (const auto& p : points) {
      lo = lo.cwiseMin(p);
      hi = hi.cwiseMax(p);
    }
    const Eigen::Vector3f center = 0.5f * (lo + hi);
    target_ = {center.x(), center.y(), center.z()};
    distance_ = std::max(1.5f, 1.6f * (hi - lo).norm() + 1.0f);
  }
  update();
}

void MapView::initializeGL() {
  gl_ok_ = initializeOpenGLFunctions();
  if (!gl_ok_) return;
  if (!program_.addShaderFromSourceCode(QOpenGLShader::Vertex, kVertexShader) ||
      !program_.addShaderFromSourceCode(QOpenGLShader::Fragment, kFragmentShader) || !program_.link()) {
    gl_ok_ = false;
    return;
  }
  glGenVertexArrays(1, &dynamic_vao_);
  glGenBuffers(1, &dynamic_vbo_);
  glBindVertexArray(dynamic_vao_);
  glBindBuffer(GL_ARRAY_BUFFER, dynamic_vbo_);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), nullptr);
  glEnableVertexAttribArray(1);
  glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(Vertex),
                        reinterpret_cast<const void*>(offsetof(Vertex, r)));
  glBindVertexArray(0);
}

QMatrix4x4 MapView::viewMatrix() const {
  // World = first camera frame: y points down, so "up" on screen is -y.
  const QVector3D offset(std::sin(yaw_) * std::cos(pitch_), -std::sin(pitch_), -std::cos(yaw_) * std::cos(pitch_));
  QMatrix4x4 view;
  view.lookAt(target_ + distance_ * offset, target_, QVector3D(0.f, -1.f, 0.f));
  return view;
}

void MapView::drawVertices(const std::vector<Vertex>& vertices, GLenum mode) {
  if (vertices.empty()) return;
  glBindVertexArray(dynamic_vao_);
  glBindBuffer(GL_ARRAY_BUFFER, dynamic_vbo_);
  glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(vertices.size() * sizeof(Vertex)), vertices.data(),
               GL_STREAM_DRAW);
  glDrawArrays(mode, 0, static_cast<GLsizei>(vertices.size()));
}

void MapView::paintGL() {
  glClearColor(0.07f, 0.08f, 0.10f, 1.f);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  if (!gl_ok_) {
    QPainter painter(this);
    painter.setPen(Qt::white);
    painter.drawText(rect(), Qt::AlignCenter, "OpenGL 3.3 core is not available");
    return;
  }
  glEnable(GL_DEPTH_TEST);
  glPointSize(2.0f);

  // Upload clouds that arrived since the last frame.
  for (Cloud& c : clouds_) {
    if (c.vbo || c.pending.empty()) continue;
    glGenVertexArrays(1, &c.vao);
    glGenBuffers(1, &c.vbo);
    glBindVertexArray(c.vao);
    glBindBuffer(GL_ARRAY_BUFFER, c.vbo);
    glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(c.pending.size() * sizeof(Vertex)), c.pending.data(),
                 GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), nullptr);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(Vertex),
                          reinterpret_cast<const void*>(offsetof(Vertex, r)));
    c.count = static_cast<GLsizei>(c.pending.size());
    c.pending.clear();
    c.pending.shrink_to_fit();
  }

  QMatrix4x4 projection;
  projection.perspective(55.f, static_cast<float>(width()) / std::max(1, height()), 0.02f, 200.f);
  const QMatrix4x4 view_projection = projection * viewMatrix();

  program_.bind();
  if (show_clouds_) {
    for (const Cloud& c : clouds_) {
      const auto it = keyframe_poses_.find(c.id);
      if (!c.vao || it == keyframe_poses_.end()) continue;
      program_.setUniformValue("mvp", view_projection * toQt(it->second));
      glBindVertexArray(c.vao);
      glDrawArrays(GL_POINTS, 0, c.count);
    }
  }
  program_.setUniformValue("mvp", view_projection);

  auto strip = [](const std::vector<Eigen::Vector3f>& points, std::array<std::uint8_t, 4> rgba) {
    std::vector<Vertex> out;
    out.reserve(points.size());
    for (const auto& p : points) out.push_back({p.x(), p.y(), p.z(), rgba[0], rgba[1], rgba[2], rgba[3]});
    return out;
  };
  if (show_groundtruth_) drawVertices(strip(groundtruth_, {150, 150, 150, 255}), GL_LINE_STRIP);
  drawVertices(strip(trajectory_, {255, 140, 30, 255}), GL_LINE_STRIP);

  std::vector<Vertex> lines;
  // Axes of the world (first camera) frame, 20 cm.
  const std::array<std::array<std::uint8_t, 4>, 3> axis_colors{{{230, 60, 60, 255}, {60, 200, 60, 255}, {70, 110, 240, 255}}};
  for (int a = 0; a < 3; ++a) {
    Vertex o{0, 0, 0, axis_colors[a][0], axis_colors[a][1], axis_colors[a][2], 255};
    Vertex e = o;
    (a == 0 ? e.x : a == 1 ? e.y : e.z) = 0.2f;
    lines.push_back(o);
    lines.push_back(e);
  }
  for (const auto& [id, pose] : keyframe_poses_) appendFrustum(lines, pose, 0.04f, {80, 150, 255, 255});
  for (const auto& [query, match] : loop_edges_) {
    const auto a = keyframe_poses_.find(query), b = keyframe_poses_.find(match);
    if (a == keyframe_poses_.end() || b == keyframe_poses_.end()) continue;
    const Eigen::Vector3d pa = a->second.translation(), pb = b->second.translation();
    lines.push_back({float(pa.x()), float(pa.y()), float(pa.z()), 230, 60, 230, 255});
    lines.push_back({float(pb.x()), float(pb.y()), float(pb.z()), 230, 60, 230, 255});
  }
  drawVertices(lines, GL_LINES);
  if (current_pose_) {
    std::vector<Vertex> camera;
    appendFrustum(camera, *current_pose_, 0.12f, {60, 230, 90, 255});
    drawVertices(camera, GL_LINES);
  }
  glBindVertexArray(0);
  program_.release();
}

void MapView::mousePressEvent(QMouseEvent* event) { last_mouse_ = event->position().toPoint(); }

void MapView::mouseMoveEvent(QMouseEvent* event) {
  const QPoint pos = event->position().toPoint();
  const QPoint delta = pos - last_mouse_;
  last_mouse_ = pos;
  if (event->buttons() & Qt::LeftButton) {
    yaw_ += 0.008f * static_cast<float>(delta.x());
    pitch_ = std::clamp(pitch_ + 0.008f * static_cast<float>(delta.y()), -1.5f, 1.5f);
  } else if (event->buttons() & (Qt::RightButton | Qt::MiddleButton)) {
    const QMatrix4x4 view = viewMatrix();
    const QVector3D right = view.row(0).toVector3D();
    const QVector3D up = view.row(1).toVector3D();
    const float k = 0.0015f * distance_;
    target_ += (-right * static_cast<float>(delta.x()) + up * static_cast<float>(delta.y())) * k;
  }
  update();
}

void MapView::mouseDoubleClickEvent(QMouseEvent*) { fitView(); }

void MapView::wheelEvent(QWheelEvent* event) {
  distance_ = std::clamp(distance_ * std::pow(0.88f, event->angleDelta().y() / 120.f), 0.1f, 100.f);
  update();
}

}  // namespace neuroslam::studio
