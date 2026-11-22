#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>

#include <QMainWindow>
#include <QString>

#include "session.hpp"
#include "system_monitor.hpp"

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QPushButton;
class QRadioButton;
class QSpinBox;
class QTimer;

namespace neuroslam::studio {

class ImagePanel;
class LatencyPlot;
class MapView;

/// Command-line options of the studio (for scripted runs and checks).
struct LaunchOptions {
  std::filesystem::path project_dir;  // holds models/ and data/
  std::optional<SessionConfig> config;  // overrides the defaults
  QString load_session;
  bool autorun = false;
  bool quit_when_done = false;
  QString screenshot;    // grab the window when the run ends
  QString save_session;  // save the session when the run ends
  QString export_map;    // export the map (.ply / .pcd) when the run ends
};

class MainWindow : public QMainWindow {
  Q_OBJECT

 public:
  explicit MainWindow(LaunchOptions options, QWidget* parent = nullptr);
  ~MainWindow() override;

 protected:
  void closeEvent(QCloseEvent* event) override;

 private:
  QWidget* buildControls();
  QWidget* buildTelemetry();
  void applyConfig(const SessionConfig& config);
  SessionConfig readConfig() const;
  void updateControls();

  void start();
  void togglePause();
  void stop();
  void tick();
  void updateFrame();
  void updateMap();
  void updateTelemetry();
  void runEnded();
  void showResult(const RunResult& result);
  void exportMap();
  void saveSession(const QString& path);
  void loadSession(const QString& path);
  void log(const QString& line);

  LaunchOptions options_;
  Session session_;
  SystemMonitor monitor_;
  SessionState last_state_ = SessionState::Idle;
  std::uint64_t last_frame_seq_ = 0;
  int tick_count_ = 0;
  std::chrono::steady_clock::time_point rate_time_;
  std::size_t rate_captured_ = 0, rate_tracked_ = 0;
  double capture_fps_ = 0.0, tracked_fps_ = 0.0;
  std::optional<RunResult> shown_result_;  // last finished or loaded run

  // Controls.
  QRadioButton* dataset_radio_ = nullptr;
  QRadioButton* camera_radio_ = nullptr;
  QLineEdit* dataset_edit_ = nullptr;
  QSpinBox* camera_index_ = nullptr;
  QLineEdit* calibration_edit_ = nullptr;
  QComboBox* features_combo_ = nullptr;
  QComboBox* matcher_combo_ = nullptr;
  QComboBox* depth_combo_ = nullptr;
  QDoubleSpinBox* depth_align_spin_ = nullptr;
  QComboBox* device_combo_ = nullptr;
  QComboBox* backend_combo_ = nullptr;
  QCheckBox* every_frame_check_ = nullptr;
  QCheckBox* pacing_check_ = nullptr;
  QPushButton* start_button_ = nullptr;
  QPushButton* pause_button_ = nullptr;
  QPushButton* stop_button_ = nullptr;
  QCheckBox* clouds_check_ = nullptr;
  QCheckBox* groundtruth_check_ = nullptr;
  QCheckBox* outlier_check_ = nullptr;
  QPushButton* export_button_ = nullptr;
  QPlainTextEdit* log_ = nullptr;
  QWidget* settings_box_ = nullptr;

  // Views.
  ImagePanel* camera_panel_ = nullptr;
  ImagePanel* depth_panel_ = nullptr;
  ImagePanel* matches_panel_ = nullptr;
  MapView* map_view_ = nullptr;
  LatencyPlot* latency_plot_ = nullptr;
  QLabel* stats_label_ = nullptr;
  QLabel* latency_label_ = nullptr;
  QLabel* system_label_ = nullptr;
  QTimer* timer_ = nullptr;
};

}  // namespace neuroslam::studio
