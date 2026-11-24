#include "main_window.hpp"

#include <algorithm>
#include <cmath>

#include <QApplication>
#include <QButtonGroup>
#include <QCheckBox>
#include <QCloseEvent>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFile>
#include <QFileDialog>
#include <QFormLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QRadioButton>
#include <QScrollArea>
#include <QSpinBox>
#include <QSplitter>
#include <QStatusBar>
#include <QTimer>
#include <QToolButton>
#include <QVBoxLayout>

#include <Eigen/Geometry>
#include <opencv2/imgproc.hpp>

#include "map_view.hpp"
#include "widgets.hpp"

namespace neuroslam::studio {
namespace {

constexpr double kDepthDisplayMaxM = 5.0;
constexpr int kMaxDrawnMatches = 150;

QString toQt(const std::filesystem::path& p) { return QString::fromStdWString(p.wstring()); }
std::filesystem::path toPath(const QString& s) { return std::filesystem::path(s.toStdWString()); }

QImage toImage(const cv::Mat& bgr) {
  return QImage(bgr.data, bgr.cols, bgr.rows, static_cast<int>(bgr.step), QImage::Format_BGR888).copy();
}

QString metres(double m) { return QString::number(m, 'f', 4) + " m"; }

QJsonObject accuracyJson(const AccuracyResult& a) {
  return {{"ate_rmse_m", a.ate_rmse_m}, {"ate_max_m", a.ate_max_m},   {"ate_sim3_m", a.ate_sim3_m},
          {"sim3_scale", a.sim3_scale}, {"rpe_trans_m", a.rpe_trans_m}, {"rpe_rot_deg", a.rpe_rot_deg},
          {"pairs", static_cast<qint64>(a.pairs)}};
}

AccuracyResult accuracyFromJson(const QJsonObject& o) {
  AccuracyResult a;
  a.ate_rmse_m = o["ate_rmse_m"].toDouble();
  a.ate_max_m = o["ate_max_m"].toDouble();
  a.ate_sim3_m = o["ate_sim3_m"].toDouble();
  a.sim3_scale = o["sim3_scale"].toDouble(1.0);
  a.rpe_trans_m = o["rpe_trans_m"].toDouble();
  a.rpe_rot_deg = o["rpe_rot_deg"].toDouble();
  a.pairs = static_cast<std::size_t>(o["pairs"].toInteger());
  return a;
}

QString accuracyLine(const char* label, const AccuracyResult& a) {
  return QString("%1  ATE RMSE %2 (max %3)  Sim3 %4 (scale %5)  RPE %6 / %7 deg")
      .arg(label)
      .arg(metres(a.ate_rmse_m), metres(a.ate_max_m), metres(a.ate_sim3_m))
      .arg(a.sim3_scale, 0, 'f', 3)
      .arg(metres(a.rpe_trans_m))
      .arg(a.rpe_rot_deg, 0, 'f', 3);
}

QString stageRow(const char* name, const RollingSeries& s) {
  return QString("<tr><td>%1</td><td align=right>%2</td><td align=right>%3</td></tr>")
      .arg(name)
      .arg(s.mean(), 0, 'f', 1)
      .arg(s.percentile(95), 0, 'f', 1);
}

}  // namespace

MainWindow::MainWindow(LaunchOptions options, QWidget* parent) : QMainWindow(parent), options_(std::move(options)) {
  setWindowTitle("NeuroSLAM Perception Studio");

  camera_panel_ = new ImagePanel("Camera + keypoints");
  depth_panel_ = new ImagePanel("Depth");
  matches_panel_ = new ImagePanel("Matches: keyframe | current");
  map_view_ = new MapView;

  auto* views = new QWidget;
  auto* grid = new QGridLayout(views);
  grid->setContentsMargins(0, 0, 0, 0);
  grid->setSpacing(4);
  grid->addWidget(camera_panel_, 0, 0);
  grid->addWidget(depth_panel_, 1, 0);
  grid->addWidget(matches_panel_, 2, 0);
  grid->addWidget(map_view_, 0, 1, 2, 1);
  grid->addWidget(buildTelemetry(), 2, 1);
  grid->setColumnStretch(0, 2);
  grid->setColumnStretch(1, 3);
  for (int r = 0; r < 3; ++r) grid->setRowStretch(r, 1);

  auto* splitter = new QSplitter;
  splitter->addWidget(buildControls());
  splitter->addWidget(views);
  splitter->setStretchFactor(1, 1);
  setCentralWidget(splitter);
  resize(1600, 960);

  // Defaults, then command-line overrides.
  SessionConfig defaults;
  defaults.models = options_.project_dir / "models";
  defaults.dataset = options_.project_dir / "data" / "rgbd_dataset_freiburg1_xyz";
  applyConfig(options_.config.value_or(defaults));

  timer_ = new QTimer(this);
  connect(timer_, &QTimer::timeout, this, &MainWindow::tick);
  timer_->start(33);
  rate_time_ = std::chrono::steady_clock::now();
  updateControls();
  statusBar()->showMessage("Idle");

  if (!options_.load_session.isEmpty()) loadSession(options_.load_session);
  if (options_.autorun) {
    QTimer::singleShot(200, this, &MainWindow::start);
  } else if (!options_.screenshot.isEmpty()) {
    // Scripted check of a loaded session: grab once the views have painted.
    QTimer::singleShot(1500, this, [this] {
      grab().save(options_.screenshot);
      if (options_.quit_when_done) QApplication::exit(0);
    });
  }
}

MainWindow::~MainWindow() = default;

QWidget* MainWindow::buildControls() {
  auto* panel = new QWidget;
  auto* layout = new QVBoxLayout(panel);

  // Settings (disabled while a run is active).
  settings_box_ = new QWidget;
  auto* settings = new QVBoxLayout(settings_box_);
  settings->setContentsMargins(0, 0, 0, 0);

  auto* source = new QGroupBox("Source");
  auto* source_layout = new QGridLayout(source);
  dataset_radio_ = new QRadioButton("TUM dataset");
  camera_radio_ = new QRadioButton("Webcam");
  auto* group = new QButtonGroup(source);
  group->addButton(dataset_radio_);
  group->addButton(camera_radio_);
  dataset_edit_ = new QLineEdit;
  auto* dataset_browse = new QToolButton;
  dataset_browse->setText("...");
  connect(dataset_browse, &QToolButton::clicked, this, [this] {
    const QString dir = QFileDialog::getExistingDirectory(this, "TUM sequence", dataset_edit_->text());
    if (!dir.isEmpty()) dataset_edit_->setText(dir);
  });
  camera_index_ = new QSpinBox;
  camera_index_->setRange(0, 9);
  calibration_edit_ = new QLineEdit;
  calibration_edit_->setPlaceholderText("calibration .yaml");
  auto* calibration_browse = new QToolButton;
  calibration_browse->setText("...");
  connect(calibration_browse, &QToolButton::clicked, this, [this] {
    const QString file =
        QFileDialog::getOpenFileName(this, "Camera calibration", calibration_edit_->text(), "OpenCV YAML (*.yaml *.yml)");
    if (!file.isEmpty()) calibration_edit_->setText(file);
  });
  source_layout->addWidget(dataset_radio_, 0, 0, 1, 2);
  source_layout->addWidget(dataset_edit_, 1, 0);
  source_layout->addWidget(dataset_browse, 1, 1);
  source_layout->addWidget(camera_radio_, 2, 0);
  source_layout->addWidget(camera_index_, 2, 1);
  source_layout->addWidget(calibration_edit_, 3, 0);
  source_layout->addWidget(calibration_browse, 3, 1);
  settings->addWidget(source);

  auto* perception = new QGroupBox("Perception");
  auto* perception_layout = new QFormLayout(perception);
  features_combo_ = new QComboBox;
  features_combo_->addItem("ORB", "orb");
  features_combo_->addItem("SuperPoint", "superpoint");
  features_combo_->addItem("DISK", "disk");
  matcher_combo_ = new QComboBox;
  matcher_combo_->addItem("Ratio test", "ratio");
  matcher_combo_->addItem("LightGlue", "lightglue");
  matcher_combo_->setToolTip("LightGlue matches SuperPoint features only");
  connect(features_combo_, &QComboBox::currentIndexChanged, this, [this] { updateControls(); });
  depth_combo_ = new QComboBox;
  depth_combo_->addItem("Sensor (Kinect)", "sensor");
  // Item data: "sensor", or the neural depth model (metric models only).
  depth_combo_->addItem("Neural: Depth Anything V2-S", "da2-s");
  depth_combo_->addItem("Neural: Depth Anything V2-B", "da2-b");
  depth_combo_->addItem("Neural: Depth Anything V2-S, FP16", "da2-s-fp16");
  connect(depth_combo_, &QComboBox::currentIndexChanged, this, [this] { updateControls(); });
  depth_align_spin_ = new QDoubleSpinBox;
  depth_align_spin_->setRange(0.0, 1.0);
  depth_align_spin_->setSingleStep(0.25);
  depth_align_spin_->setDecimals(2);
  depth_align_spin_->setSpecialValueText("off");
  depth_align_spin_->setToolTip("Neural depth only: rescale each new keyframe's depth by estimate^A, the scale\n"
                                "measured against the current keyframe. 1 chains every keyframe to the first\n"
                                "one's scale: it helps slow motion (fr2/xyz) but its errors accumulate on fast\n"
                                "motion (fr1/desk), so it is off by default (docs/EXPERIMENTS.md, Experiment 2b).");
  device_combo_ = new QComboBox;
  device_combo_->addItem("DirectML", "dml");
  device_combo_->addItem("CPU", "cpu");
  perception_layout->addRow("Features", features_combo_);
  perception_layout->addRow("Matcher", matcher_combo_);
  perception_layout->addRow("Depth", depth_combo_);
  perception_layout->addRow("Scale alignment", depth_align_spin_);
  perception_layout->addRow("Device", device_combo_);
  settings->addWidget(perception);

  auto* backend = new QGroupBox("Backend");
  auto* backend_layout = new QVBoxLayout(backend);
  backend_combo_ = new QComboBox;
  backend_combo_->addItem("Off (odometry only)", "off");
  backend_combo_->addItem("Local bundle adjustment", "ba");
  backend_combo_->addItem("Local BA + loop closure", "loops");
  every_frame_check_ = new QCheckBox("Process every frame (no drops)");
  every_frame_check_->setToolTip("On: the capture queue blocks, so results match neuroslam_vo.\n"
                                 "Off: real-time behaviour, frames are dropped when tracking falls behind.");
  pacing_check_ = new QCheckBox("Replay at 30 FPS");
  backend_layout->addWidget(backend_combo_);
  backend_layout->addWidget(every_frame_check_);
  backend_layout->addWidget(pacing_check_);
  settings->addWidget(backend);
  layout->addWidget(settings_box_);

  connect(camera_radio_, &QRadioButton::toggled, this, [this](bool live) {
    if (live && depth_combo_->currentData().toString() == "sensor") {
      depth_combo_->setCurrentIndex(depth_combo_->findData("da2-s"));
    }
    updateControls();
  });

  auto* run = new QGroupBox("Run");
  auto* run_layout = new QHBoxLayout(run);
  start_button_ = new QPushButton("Start");
  pause_button_ = new QPushButton("Pause");
  stop_button_ = new QPushButton("Stop");
  connect(start_button_, &QPushButton::clicked, this, &MainWindow::start);
  connect(pause_button_, &QPushButton::clicked, this, &MainWindow::togglePause);
  connect(stop_button_, &QPushButton::clicked, this, &MainWindow::stop);
  run_layout->addWidget(start_button_);
  run_layout->addWidget(pause_button_);
  run_layout->addWidget(stop_button_);
  layout->addWidget(run);

  auto* map = new QGroupBox("Map");
  auto* map_layout = new QVBoxLayout(map);
  clouds_check_ = new QCheckBox("Show keyframe clouds");
  clouds_check_->setChecked(true);
  groundtruth_check_ = new QCheckBox("Show ground truth");
  groundtruth_check_->setChecked(true);
  outlier_check_ = new QCheckBox("Outlier filter on export");
  outlier_check_->setChecked(true);
  export_button_ = new QPushButton("Export map (PLY / PCD)...");
  auto* fit_button = new QPushButton("Fit view");
  connect(clouds_check_, &QCheckBox::toggled, map_view_, &MapView::setShowClouds);
  connect(groundtruth_check_, &QCheckBox::toggled, map_view_, &MapView::setShowGroundTruth);
  connect(export_button_, &QPushButton::clicked, this, &MainWindow::exportMap);
  connect(fit_button, &QPushButton::clicked, map_view_, &MapView::fitView);
  map_layout->addWidget(clouds_check_);
  map_layout->addWidget(groundtruth_check_);
  map_layout->addWidget(fit_button);
  map_layout->addWidget(outlier_check_);
  map_layout->addWidget(export_button_);
  layout->addWidget(map);

  auto* session = new QGroupBox("Session");
  auto* session_layout = new QHBoxLayout(session);
  auto* save = new QPushButton("Save...");
  auto* load = new QPushButton("Load...");
  connect(save, &QPushButton::clicked, this, [this] {
    const QString file = QFileDialog::getSaveFileName(this, "Save session", {}, "NeuroSLAM session (*.json)");
    if (!file.isEmpty()) saveSession(file);
  });
  connect(load, &QPushButton::clicked, this, [this] {
    const QString file = QFileDialog::getOpenFileName(this, "Load session", {}, "NeuroSLAM session (*.json)");
    if (!file.isEmpty()) loadSession(file);
  });
  session_layout->addWidget(save);
  session_layout->addWidget(load);
  layout->addWidget(session);

  log_ = new QPlainTextEdit;
  log_->setReadOnly(true);
  log_->setMinimumHeight(160);
  QFont mono("Consolas");
  mono.setPointSize(8);
  log_->setFont(mono);
  layout->addWidget(log_, 1);

  auto* scroll = new QScrollArea;
  scroll->setWidget(panel);
  scroll->setWidgetResizable(true);
  scroll->setMinimumWidth(330);
  scroll->setMaximumWidth(420);
  return scroll;
}

QWidget* MainWindow::buildTelemetry() {
  auto* panel = new QWidget;
  auto* layout = new QVBoxLayout(panel);
  layout->setContentsMargins(4, 4, 4, 4);
  latency_plot_ = new LatencyPlot;
  layout->addWidget(latency_plot_, 1);
  auto* row = new QHBoxLayout;
  stats_label_ = new QLabel;
  latency_label_ = new QLabel;
  system_label_ = new QLabel;
  for (QLabel* l : {stats_label_, latency_label_, system_label_}) {
    l->setTextFormat(Qt::RichText);
    l->setAlignment(Qt::AlignTop | Qt::AlignLeft);
    row->addWidget(l, 1);
  }
  layout->addLayout(row);
  return panel;
}

void MainWindow::applyConfig(const SessionConfig& c) {
  (c.live ? camera_radio_ : dataset_radio_)->setChecked(true);
  dataset_edit_->setText(toQt(c.dataset));
  camera_index_->setValue(c.camera_index);
  calibration_edit_->setText(toQt(c.calibration));
  features_combo_->setCurrentIndex(std::max(0, features_combo_->findData(QString::fromStdString(c.features))));
  matcher_combo_->setCurrentIndex(std::max(0, matcher_combo_->findData(QString::fromStdString(c.matcher))));
  const std::string depth_item = c.depth == "neural" ? c.depth_model : "sensor";
  depth_combo_->setCurrentIndex(std::max(0, depth_combo_->findData(QString::fromStdString(depth_item))));
  depth_align_spin_->setValue(c.depth_align);
  device_combo_->setCurrentIndex(c.device == Device::Cpu ? 1 : 0);
  backend_combo_->setCurrentIndex(!c.slam ? 0 : c.loops ? 2 : 1);
  every_frame_check_->setChecked(c.every_frame);
  pacing_check_->setChecked(c.pacing);
  options_.config = c;  // keeps fields without a control (models, BA window, ...)
}

SessionConfig MainWindow::readConfig() const {
  SessionConfig c = options_.config.value_or(SessionConfig{});
  c.live = camera_radio_->isChecked();
  c.dataset = toPath(dataset_edit_->text());
  c.camera_index = camera_index_->value();
  c.calibration = toPath(calibration_edit_->text());
  c.features = features_combo_->currentData().toString().toStdString();
  c.matcher = c.features == "superpoint" ? matcher_combo_->currentData().toString().toStdString() : "ratio";
  const std::string depth_item = depth_combo_->currentData().toString().toStdString();
  c.depth = depth_item == "sensor" ? "sensor" : "neural";
  if (c.depth == "neural") c.depth_model = depth_item;
  c.depth_align = c.depth == "neural" ? depth_align_spin_->value() : 0.0;
  c.device = device_combo_->currentData().toString() == "cpu" ? Device::Cpu : Device::DirectML;
  const QString backend = backend_combo_->currentData().toString();
  c.slam = backend != "off";
  c.loops = backend == "loops";
  c.every_frame = every_frame_check_->isChecked();
  c.pacing = pacing_check_->isChecked();
  return c;
}

void MainWindow::updateControls() {
  const SessionState s = session_.state();
  const bool active = s == SessionState::Loading || s == SessionState::Running || s == SessionState::Paused;
  settings_box_->setEnabled(!active);
  const bool live = camera_radio_->isChecked();
  dataset_edit_->setEnabled(!live);
  camera_index_->setEnabled(live);
  calibration_edit_->setEnabled(live);
  pacing_check_->setEnabled(!live);
  depth_combo_->setEnabled(!live);  // the webcam has no depth sensor
  depth_align_spin_->setEnabled(depth_combo_->currentData().toString() != "sensor");
  matcher_combo_->setEnabled(features_combo_->currentData().toString() == "superpoint");
  start_button_->setEnabled(!active);
  pause_button_->setEnabled(s == SessionState::Running || s == SessionState::Paused);
  pause_button_->setText(s == SessionState::Paused ? "Resume" : "Pause");
  stop_button_->setEnabled(active);
  export_button_->setEnabled(s == SessionState::Finished);
}

void MainWindow::start() {
  const SessionConfig config = readConfig();
  map_view_->clearMap();
  camera_panel_->setImage({});
  depth_panel_->setImage({});
  matches_panel_->setImage({});
  last_frame_seq_ = 0;
  shown_result_.reset();
  rate_captured_ = rate_tracked_ = 0;
  rate_time_ = std::chrono::steady_clock::now();
  try {
    session_.start(config);
  } catch (const std::exception& e) {
    QMessageBox::warning(this, "Start", e.what());
    return;
  }
  const QString backend = !config.slam ? "off" : config.loops ? "BA + loops" : "BA";
  log(QString("Start: %1, features %2 (%3), depth %4, device %5, backend %6, %7")
          .arg(config.live ? QString("webcam %1").arg(config.camera_index) : toQt(config.dataset.filename()))
          .arg(QString::fromStdString(config.features), QString::fromStdString(config.matcher),
               QString::fromStdString(config.depth == "neural" ? config.depth_model : config.depth) + (config.depth_align > 0.0 ? QString(" (scale alignment %1)").arg(config.depth_align) : QString()),
               QString::fromLatin1(deviceName(config.device)), backend,
               QString(config.every_frame ? "every frame" : "real time (drops allowed)")));
  last_state_ = SessionState::Idle;
  updateControls();
}

void MainWindow::togglePause() { session_.setPaused(session_.state() == SessionState::Running); }

void MainWindow::stop() { session_.stop(); }

void MainWindow::tick() {
  ++tick_count_;
  const SessionState state = session_.state();
  if (state != last_state_) {
    const SessionState previous = last_state_;
    last_state_ = state;
    statusBar()->showMessage(
        QString("%1 - %2").arg(QString::fromLatin1(stateName(state)), QString::fromStdString(session_.message())));
    if (state == SessionState::Failed) log("Failed: " + QString::fromStdString(session_.message()));
    if (state == SessionState::Running && previous == SessionState::Loading) log("Models loaded, running");
    updateControls();
    if (state == SessionState::Finished || state == SessionState::Failed) {
      updateFrame();
      updateMap();
      updateTelemetry();
      runEnded();
      return;
    }
  }
  if (state == SessionState::Running || state == SessionState::Paused) {
    updateFrame();
    if (tick_count_ % 3 == 0) updateMap();
  }
  if (tick_count_ % 15 == 0) updateTelemetry();
}

void MainWindow::updateFrame() {
  const FrameView f = session_.frame();
  if (f.seq == 0 || f.seq == last_frame_seq_) return;
  last_frame_seq_ = f.seq;

  // Camera with keypoints: inliers green, the rest amber.
  cv::Mat camera = f.color.clone();
  for (const cv::Point2f& p : f.keypoints) cv::circle(camera, p, 2, {0, 190, 255}, 1, cv::LINE_AA);
  for (const auto& m : f.matches) cv::circle(camera, m.second, 3, {80, 230, 80}, 1, cv::LINE_AA);
  camera_panel_->setImage(toImage(camera));
  const char* status = f.status == TrackStatus::Tracked ? "tracked" : f.status == TrackStatus::Lost ? "LOST" : "init";
  camera_panel_->setCaption(
      QString("frame %1, %2 keypoints, %3 inliers, %4").arg(f.id).arg(f.keypoints.size()).arg(f.inliers).arg(status));

  if (!f.depth.empty()) {
    cv::Mat depth8, colored;
    f.depth.convertTo(depth8, CV_8U, 255.0 / kDepthDisplayMaxM);
    cv::applyColorMap(depth8, colored, cv::COLORMAP_TURBO);
    colored.setTo(cv::Scalar::all(0), f.depth <= 0.f);
    depth_panel_->setImage(toImage(colored));
    depth_panel_->setCaption(QString("0 - %1 m").arg(kDepthDisplayMaxM));
  }

  // Keyframe | current, with the PnP inliers joined.
  cv::Mat reference;
  if (!f.reference_gray.empty()) cv::cvtColor(f.reference_gray, reference, cv::COLOR_GRAY2BGR);
  if (!reference.empty() && reference.size() == f.color.size()) {
    cv::Mat pair;
    cv::hconcat(reference, f.color, pair);
    const cv::Point2f shift(static_cast<float>(f.color.cols), 0.f);
    const std::size_t step = std::max<std::size_t>(1, f.matches.size() / kMaxDrawnMatches);
    for (std::size_t i = 0; i < f.matches.size(); i += step) {
      const auto& [a, b] = f.matches[i];
      cv::line(pair, a, b + shift, {80, 230, 80}, 1, cv::LINE_AA);
    }
    matches_panel_->setImage(toImage(pair));
    matches_panel_->setCaption(QString("%1 inliers").arg(f.matches.size()));
  }
  map_view_->setCurrentPose(f.T_world_cam);
}

void MainWindow::updateMap() {
  MapState m = session_.map(map_view_->cloudCount());
  for (const auto& [id, cloud] : m.new_clouds) map_view_->addCloud(id, cloud);
  map_view_->setKeyframePoses(std::move(m.keyframe_poses));
  map_view_->setTrajectory(std::move(m.trajectory));
  map_view_->setLoopEdges(std::move(m.loop_edges));
  map_view_->setGroundTruth(std::move(m.groundtruth));
}

void MainWindow::updateTelemetry() {
  const Telemetry t = session_.telemetry();
  const auto now = std::chrono::steady_clock::now();
  const double dt = std::chrono::duration<double>(now - rate_time_).count();
  if (dt >= 1.0) {
    capture_fps_ = static_cast<double>(t.captured - std::min(t.captured, rate_captured_)) / dt;
    tracked_fps_ = static_cast<double>(t.tracked - std::min(t.tracked, rate_tracked_)) / dt;
    rate_captured_ = t.captured;
    rate_tracked_ = t.tracked;
    rate_time_ = now;

    const SystemSample s = monitor_.sample();
    QString gpu = s.gpu_percent ? QString("%1 %").arg(*s.gpu_percent, 0, 'f', 0) : QString("n/a");
    QString gpu_memory = s.gpu_memory_mb ? QString("%1 MB").arg(*s.gpu_memory_mb, 0, 'f', 0) : QString("n/a");
    system_label_->setText(QString("<b>System (this process)</b><table>"
                                   "<tr><td>CPU</td><td align=right>%1 %</td></tr>"
                                   "<tr><td>RAM (working set)</td><td align=right>%2 MB</td></tr>"
                                   "<tr><td>RAM (private)</td><td align=right>%3 MB</td></tr>"
                                   "<tr><td>GPU</td><td align=right>%4</td></tr>"
                                   "<tr><td>GPU memory</td><td align=right>%5</td></tr></table>")
                               .arg(s.cpu_percent, 0, 'f', 0)
                               .arg(s.working_set_mb, 0, 'f', 0)
                               .arg(s.private_mb, 0, 'f', 0)
                               .arg(gpu, gpu_memory));
  }
  const bool active = session_.state() == SessionState::Running;
  stats_label_->setText(QString("<b>Pipeline</b><table>"
                                "<tr><td>Capture</td><td align=right>%1 FPS</td></tr>"
                                "<tr><td>Tracked</td><td align=right>%2 FPS</td></tr>"
                                "<tr><td>Frames</td><td align=right>%3 / %4</td></tr>"
                                "<tr><td>Dropped</td><td align=right>%5</td></tr>"
                                "<tr><td>Lost</td><td align=right>%6</td></tr>"
                                "<tr><td>Keyframes</td><td align=right>%7</td></tr>"
                                "<tr><td>Loops</td><td align=right>%8</td></tr></table>")
                            .arg(active ? capture_fps_ : 0.0, 0, 'f', 1)
                            .arg(active ? tracked_fps_ : 0.0, 0, 'f', 1)
                            .arg(t.tracked)
                            .arg(t.captured)
                            .arg(t.dropped)
                            .arg(t.lost)
                            .arg(t.keyframes)
                            .arg(t.loops));
  latency_label_->setText(QString("<b>Latency (last %1)</b><table><tr><td></td><td align=right>mean</td>"
                                  "<td align=right>p95 ms</td></tr>%2%3%4%5%6</table>")
                              .arg(RollingSeries::kCapacity)
                              .arg(stageRow("capture", t.capture_ms), stageRow("perceive", t.perceive_ms),
                                   stageRow("track", t.track_ms), stageRow("keyframe", t.keyframe_ms),
                                   stageRow("end-to-end", t.end_to_end_ms)));
  latency_plot_->setSeries({{"perceive", QColor(90, 160, 255), t.perceive_ms.values()},
                            {"track", QColor(255, 170, 60), t.track_ms.values()},
                            {"end-to-end", QColor(230, 90, 120), t.end_to_end_ms.values()}});
}

void MainWindow::runEnded() {
  if (const auto result = session_.result()) {
    showResult(*result);
    shown_result_ = result;
  }
  map_view_->fitView();
  // Scripted runs: let the views repaint once, then save / grab / quit.
  if (options_.autorun && (!options_.screenshot.isEmpty() || !options_.save_session.isEmpty() ||
                           !options_.export_map.isEmpty() || options_.quit_when_done)) {
    QTimer::singleShot(1500, this, [this] {
      if (!options_.export_map.isEmpty() && session_.state() == SessionState::Finished) {
        try {
          const MapExport e = session_.exportMap(toPath(options_.export_map), 0.01, outlier_check_->isChecked());
          log(QString("Map: %1 raw points -> %2 after 1 cm voxel grid -> %3 written to %4")
                  .arg(e.raw)
                  .arg(e.voxelized)
                  .arg(e.filtered)
                  .arg(options_.export_map));
        } catch (const std::exception& ex) {
          log(QString("Export failed: ") + ex.what());
        }
      }
      if (!options_.save_session.isEmpty()) saveSession(options_.save_session);
      if (!options_.screenshot.isEmpty()) grab().save(options_.screenshot);
      if (options_.quit_when_done) {
        QApplication::exit(session_.state() == SessionState::Finished ? 0 : 1);
      }
    });
  }
}

void MainWindow::showResult(const RunResult& r) {
  log(QString("Run finished: %1 frames (%2 captured, %3 dropped, %4 lost), %5 keyframes, %6 loops")
          .arg(r.frames)
          .arg(r.captured)
          .arg(r.dropped)
          .arg(r.lost)
          .arg(r.keyframes)
          .arg(r.loops));
  log(QString("Wall %1 s; end-to-end p50 %2 ms, p95 %3 ms")
          .arg(r.wall_s, 0, 'f', 1)
          .arg(r.end_to_end_p50_ms, 0, 'f', 1)
          .arg(r.end_to_end_p95_ms, 0, 'f', 1));
  const SessionConfig c = session_.config();
  if (r.odometry && r.final && c.slam) {
    log(accuracyLine("Odometry", *r.odometry));
    log(accuracyLine("Backend ", *r.final));
  } else if (r.final) {
    log(accuracyLine("Odometry", *r.final));
  } else {
    log("No ground truth: accuracy not computed");
  }
}

void MainWindow::exportMap() {
  const QString file =
      QFileDialog::getSaveFileName(this, "Export map", "map.ply", "PLY binary (*.ply);;PCD ASCII (*.pcd)");
  if (file.isEmpty()) return;
  QApplication::setOverrideCursor(Qt::WaitCursor);
  try {
    const MapExport e = session_.exportMap(toPath(file), 0.01, outlier_check_->isChecked());
    QApplication::restoreOverrideCursor();
    log(QString("Map: %1 raw points -> %2 after 1 cm voxel grid -> %3 written to %4")
            .arg(e.raw)
            .arg(e.voxelized)
            .arg(e.filtered)
            .arg(file));
  } catch (const std::exception& ex) {
    QApplication::restoreOverrideCursor();
    QMessageBox::warning(this, "Export map", ex.what());
  }
}

void MainWindow::saveSession(const QString& path) {
  const SessionConfig c = readConfig();
  QJsonObject config{{"live", c.live},
                     {"dataset", toQt(c.dataset)},
                     {"camera_index", c.camera_index},
                     {"calibration", toQt(c.calibration)},
                     {"features", QString::fromStdString(c.features)},
                     {"matcher", QString::fromStdString(c.matcher)},
                     {"depth", QString::fromStdString(c.depth)},
                     {"depth_model", QString::fromStdString(c.depth_model)},
                     {"device", deviceName(c.device)},
                     {"models", toQt(c.models)},
                     {"slam", c.slam},
                     {"loops", c.loops},
                     {"ba_window", c.ba_window},
                     {"depth_edge", c.depth_edge},
                     {"depth_align", c.depth_align},
                     {"every_frame", c.every_frame},
                     {"pacing", c.pacing},
                     {"fps", c.fps}};
  QJsonObject root{{"format", "neuroslam-session-1"}, {"config", config}};
  if (shown_result_) {
    const RunResult& r = *shown_result_;
    QJsonObject result{{"frames", static_cast<qint64>(r.frames)},       {"captured", static_cast<qint64>(r.captured)},
                       {"dropped", static_cast<qint64>(r.dropped)},     {"lost", static_cast<qint64>(r.lost)},
                       {"keyframes", static_cast<qint64>(r.keyframes)}, {"loops", static_cast<qint64>(r.loops)},
                       {"wall_s", r.wall_s},                            {"stream_s", r.stream_s},
                       {"end_to_end_p50_ms", r.end_to_end_p50_ms},      {"end_to_end_p95_ms", r.end_to_end_p95_ms}};
    if (r.odometry) result["odometry"] = accuracyJson(*r.odometry);
    if (r.final) result["final"] = accuracyJson(*r.final);
    root["result"] = result;
    QJsonArray trajectory;
    for (const StampedPose& p : r.trajectory) {
      const Eigen::Vector3d t = p.T_world_cam.translation();
      const Eigen::Quaterniond q(p.T_world_cam.rotation());
      trajectory.append(QJsonArray{p.timestamp, t.x(), t.y(), t.z(), q.x(), q.y(), q.z(), q.w()});
    }
    root["trajectory"] = trajectory;
  }
  QFile file(path);
  if (!file.open(QIODevice::WriteOnly) || file.write(QJsonDocument(root).toJson()) < 0) {
    log("Cannot write " + path);
    return;
  }
  log("Session saved to " + path);
}

void MainWindow::loadSession(const QString& path) {
  QFile file(path);
  if (!file.open(QIODevice::ReadOnly)) {
    log("Cannot read " + path);
    return;
  }
  const QJsonObject root = QJsonDocument::fromJson(file.readAll()).object();
  if (root["format"].toString() != "neuroslam-session-1") {
    log(path + " is not a NeuroSLAM session");
    return;
  }
  const QJsonObject o = root["config"].toObject();
  SessionConfig c;
  c.live = o["live"].toBool();
  c.dataset = toPath(o["dataset"].toString());
  c.camera_index = o["camera_index"].toInt();
  c.calibration = toPath(o["calibration"].toString());
  c.features = o["features"].toString("orb").toStdString();
  c.matcher = o["matcher"].toString("ratio").toStdString();  // sessions before Phase 8 have none
  c.depth = o["depth"].toString("sensor").toStdString();
  c.depth_model = o["depth_model"].toString("da2-s").toStdString();  // sessions before Phase 10 have none
  c.device = o["device"].toString() == "cpu" ? Device::Cpu : Device::DirectML;
  c.models = toPath(o["models"].toString("models"));
  c.slam = o["slam"].toBool(true);
  c.loops = o["loops"].toBool(true);
  c.ba_window = o["ba_window"].toInt(8);
  c.depth_edge = o["depth_edge"].toDouble(0.0);
  c.depth_align = std::clamp(o["depth_align"].toDouble(0.0), 0.0, 1.0);  // sessions before Phase 9 have none
  c.every_frame = o["every_frame"].toBool(true);
  c.pacing = o["pacing"].toBool(true);
  c.fps = o["fps"].toDouble(30.0);
  applyConfig(c);
  updateControls();
  log("Session loaded from " + path);

  if (root.contains("result")) {
    const QJsonObject r = root["result"].toObject();
    RunResult result;
    result.frames = static_cast<std::size_t>(r["frames"].toInteger());
    result.captured = static_cast<std::size_t>(r["captured"].toInteger());
    result.dropped = static_cast<std::size_t>(r["dropped"].toInteger());
    result.lost = static_cast<std::size_t>(r["lost"].toInteger());
    result.keyframes = static_cast<std::size_t>(r["keyframes"].toInteger());
    result.loops = static_cast<std::size_t>(r["loops"].toInteger());
    result.wall_s = r["wall_s"].toDouble();
    result.stream_s = r["stream_s"].toDouble();
    result.end_to_end_p50_ms = r["end_to_end_p50_ms"].toDouble();
    result.end_to_end_p95_ms = r["end_to_end_p95_ms"].toDouble();
    if (r.contains("odometry")) result.odometry = accuracyFromJson(r["odometry"].toObject());
    if (r.contains("final")) result.final = accuracyFromJson(r["final"].toObject());
    std::vector<Eigen::Vector3f> positions;
    for (const QJsonValue& v : root["trajectory"].toArray()) {
      const QJsonArray a = v.toArray();
      if (a.size() != 8) continue;
      const Eigen::Vector3d t(a[1].toDouble(), a[2].toDouble(), a[3].toDouble());
      const Eigen::Quaterniond q(a[7].toDouble(), a[4].toDouble(), a[5].toDouble(), a[6].toDouble());
      Pose pose = Pose::Identity();
      pose.linear() = q.normalized().toRotationMatrix();
      pose.translation() = t;
      result.trajectory.push_back({a[0].toDouble(), pose});
      positions.push_back(t.cast<float>());
    }
    if (session_.state() != SessionState::Running && session_.state() != SessionState::Paused) {
      map_view_->clearMap();
      map_view_->setTrajectory(std::move(positions));
      map_view_->fitView();
    }
    shown_result_ = result;
    log(QString("Saved run: %1 frames, %2 keyframes, %3 loops").arg(result.frames).arg(result.keyframes).arg(result.loops));
    if (result.odometry && c.slam) log(accuracyLine("Odometry", *result.odometry));
    if (result.final) log(accuracyLine(c.slam ? "Backend " : "Odometry", *result.final));
  }
}

void MainWindow::log(const QString& line) { log_->appendPlainText(line); }

void MainWindow::closeEvent(QCloseEvent* event) {
  session_.stop();
  event->accept();
}

}  // namespace neuroslam::studio
