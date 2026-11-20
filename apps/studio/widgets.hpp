#pragma once

#include <vector>

#include <QColor>
#include <QImage>
#include <QString>
#include <QWidget>

namespace neuroslam::studio {

/// An image scaled to fit (aspect kept) under a caption.
class ImagePanel : public QWidget {
  Q_OBJECT

 public:
  explicit ImagePanel(QString title, QWidget* parent = nullptr);
  void setImage(QImage image);
  void setCaption(QString caption);
  QSize sizeHint() const override { return {400, 300}; }

 protected:
  void paintEvent(QPaintEvent* event) override;

 private:
  QString title_, caption_;
  QImage image_;
};

/// Recent per-frame latencies of a few pipeline stages as lines.
class LatencyPlot : public QWidget {
  Q_OBJECT

 public:
  struct Series {
    QString name;
    QColor color;
    std::vector<double> values;  // ms, oldest first
  };
  explicit LatencyPlot(QWidget* parent = nullptr);
  void setSeries(std::vector<Series> series);
  QSize sizeHint() const override { return {400, 140}; }

 protected:
  void paintEvent(QPaintEvent* event) override;

 private:
  std::vector<Series> series_;
};

}  // namespace neuroslam::studio
