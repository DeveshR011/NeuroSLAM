// neuroslam_studio — Qt GUI: live camera / depth / matches views, 3D map,
// telemetry, run controls, map export and session files.
//
// Scripted use (all optional):
//   neuroslam_studio [--dataset DIR | --camera N --calib FILE] [--duration S] [--features orb|superpoint|disk] [--matcher ratio|lightglue] [--depth sensor|neural]
//                    [--depth-model NAME] [--depth-align A] [--device cpu|dml] [--backend off|ba|loops] [--drop-frames] [--no-pacing]
//                    [--models DIR] [--load-session FILE]
//                    [--autorun] [--save-session FILE] [--export-map FILE.ply|.pcd]
//                    [--screenshot FILE.png] [--quit-when-done]

#include <algorithm>
#include <filesystem>

#include <QApplication>
#include <QCommandLineParser>
#include <QDir>
#include <QPalette>
#include <QStyleFactory>
#include <QSurfaceFormat>

#include "main_window.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <timeapi.h>
#pragma comment(lib, "winmm.lib")
#endif

namespace fs = std::filesystem;
using namespace neuroslam;
using namespace neuroslam::studio;

namespace {

/// The directory holding models/: the working directory or a parent of the executable.
fs::path findProjectDir(const fs::path& exe_dir) {
  if (fs::is_directory("models")) return fs::current_path();
  for (fs::path dir = exe_dir; !dir.empty(); dir = dir.parent_path()) {
    if (fs::is_directory(dir / "models")) return dir;
    if (dir == dir.parent_path()) break;
  }
  return fs::current_path();
}

void useDarkTheme(QApplication& app) {
  app.setStyle(QStyleFactory::create("Fusion"));
  QPalette p;
  p.setColor(QPalette::Window, QColor(34, 37, 43));
  p.setColor(QPalette::WindowText, QColor(220, 223, 228));
  p.setColor(QPalette::Base, QColor(24, 26, 31));
  p.setColor(QPalette::AlternateBase, QColor(40, 43, 50));
  p.setColor(QPalette::Text, QColor(220, 223, 228));
  p.setColor(QPalette::Button, QColor(46, 50, 58));
  p.setColor(QPalette::ButtonText, QColor(220, 223, 228));
  p.setColor(QPalette::Highlight, QColor(52, 120, 220));
  p.setColor(QPalette::HighlightedText, Qt::white);
  p.setColor(QPalette::ToolTipBase, QColor(46, 50, 58));
  p.setColor(QPalette::ToolTipText, QColor(220, 223, 228));
  p.setColor(QPalette::Disabled, QPalette::Text, QColor(110, 115, 125));
  p.setColor(QPalette::Disabled, QPalette::ButtonText, QColor(110, 115, 125));
  p.setColor(QPalette::Disabled, QPalette::WindowText, QColor(110, 115, 125));
  app.setPalette(p);
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
  timeBeginPeriod(1);  // 1 ms sleeps for 30 FPS replay pacing (see neuroslam_run)
#endif
  QSurfaceFormat format;
  format.setVersion(3, 3);
  format.setProfile(QSurfaceFormat::CoreProfile);
  format.setDepthBufferSize(24);
  format.setSamples(4);
  QSurfaceFormat::setDefaultFormat(format);

  QApplication app(argc, argv);
  QApplication::setApplicationName("NeuroSLAM Perception Studio");
  useDarkTheme(app);

  QCommandLineParser parser;
  parser.setApplicationDescription("NeuroSLAM Perception Studio");
  parser.addHelpOption();
  const QCommandLineOption dataset(QStringLiteral("dataset"), "TUM sequence directory.", "DIR");
  const QCommandLineOption camera(QStringLiteral("camera"), "Webcam index instead of a dataset (needs --calib and"
                                  " neural depth).", "N");
  const QCommandLineOption calib(QStringLiteral("calib"), "Webcam calibration (OpenCV YAML).", "FILE");
  const QCommandLineOption duration(QStringLiteral("duration"), "Stop after S seconds of stream (0 = all / until"
                                    " stopped).", "S");
  const QCommandLineOption features(QStringLiteral("features"), "orb | superpoint | disk.", "NAME");
  const QCommandLineOption matcher(QStringLiteral("matcher"), "ratio | lightglue (SuperPoint only).", "NAME");
  const QCommandLineOption depth(QStringLiteral("depth"), "sensor | neural.", "NAME");
  const QCommandLineOption depth_model(QStringLiteral("depth-model"), "da2-s | da2-b | da2-s-fp16 (neural depth).",
                                       "NAME");
  const QCommandLineOption depth_align(QStringLiteral("depth-align"),
                                       "Neural depth: rescale each keyframe's depth by its scale estimate^A, 0..1.", "A");
  const QCommandLineOption device(QStringLiteral("device"), "cpu | dml.", "NAME");
  const QCommandLineOption backend(QStringLiteral("backend"), "off | ba | loops.", "MODE");
  const QCommandLineOption drop_frames(QStringLiteral("drop-frames"), "Real-time mode: drop frames when tracking falls behind.");
  const QCommandLineOption no_pacing(QStringLiteral("no-pacing"), "Replay as fast as frames load.");
  const QCommandLineOption models(QStringLiteral("models"), "Models directory.", "DIR");
  const QCommandLineOption load_session(QStringLiteral("load-session"), "Open a saved session.", "FILE");
  const QCommandLineOption autorun(QStringLiteral("autorun"), "Start a run at launch.");
  const QCommandLineOption save_session(QStringLiteral("save-session"), "Save the session when the run ends.", "FILE");
  const QCommandLineOption export_map(QStringLiteral("export-map"), "Export the map when the run ends.", "FILE");
  const QCommandLineOption screenshot(QStringLiteral("screenshot"), "Save a window screenshot when the run ends.", "FILE");
  const QCommandLineOption quit(QStringLiteral("quit-when-done"), "Exit when the run ends (code 0 if it finished).");
  parser.addOptions({dataset, camera, calib, duration, features, matcher, depth, depth_model, depth_align, device, backend, drop_frames, no_pacing, models,
                     load_session, autorun, save_session, export_map, screenshot, quit});
  parser.process(app);

  LaunchOptions options;
  options.project_dir = findProjectDir(fs::path(QCoreApplication::applicationDirPath().toStdWString()));
  SessionConfig config;
  config.models = options.project_dir / "models";
  config.dataset = options.project_dir / "data" / "rgbd_dataset_freiburg1_xyz";
  if (parser.isSet(dataset)) config.dataset = fs::absolute(fs::path(parser.value(dataset).toStdWString()));
  if (parser.isSet(camera)) {
    config.live = true;
    config.camera_index = parser.value(camera).toInt();
    config.depth = "neural";  // the webcam has no depth sensor
  }
  if (parser.isSet(calib)) config.calibration = fs::absolute(fs::path(parser.value(calib).toStdWString()));
  if (parser.isSet(duration)) config.duration_s = std::max(0.0, parser.value(duration).toDouble());
  if (parser.isSet(features)) config.features = parser.value(features).toStdString();
  if (parser.isSet(matcher)) config.matcher = parser.value(matcher).toStdString();
  if (parser.isSet(depth)) config.depth = parser.value(depth).toStdString();
  if (parser.isSet(depth_model)) config.depth_model = parser.value(depth_model).toStdString();
  if (parser.isSet(depth_align)) config.depth_align = std::clamp(parser.value(depth_align).toDouble(), 0.0, 1.0);
  if (parser.isSet(device)) config.device = parser.value(device) == "cpu" ? Device::Cpu : Device::DirectML;
  if (parser.isSet(backend)) {
    config.slam = parser.value(backend) != "off";
    config.loops = parser.value(backend) == "loops";
  }
  if (parser.isSet(drop_frames)) config.every_frame = false;
  if (parser.isSet(no_pacing)) config.pacing = false;
  if (parser.isSet(models)) config.models = fs::absolute(fs::path(parser.value(models).toStdWString()));
  options.config = config;
  options.load_session = parser.value(load_session);
  options.autorun = parser.isSet(autorun);
  options.save_session = parser.value(save_session);
  options.export_map = parser.value(export_map);
  options.screenshot = parser.value(screenshot);
  options.quit_when_done = parser.isSet(quit);

  MainWindow window(options);
  window.show();
  const int code = app.exec();
#ifdef _WIN32
  timeEndPeriod(1);
#endif
  return code;
}
