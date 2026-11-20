#include "widgets.hpp"

#include <algorithm>
#include <cmath>

#include <QPainter>
#include <QPainterPath>

namespace neuroslam::studio {
namespace {

const QColor kBackground(18, 20, 25);
const QColor kText(210, 214, 222);
const QColor kMuted(120, 126, 138);

}  // namespace

ImagePanel::ImagePanel(QString title, QWidget* parent) : QWidget(parent), title_(std::move(title)) {
  setMinimumSize(200, 150);
}

void ImagePanel::setImage(QImage image) {
  image_ = std::move(image);
  update();
}

void ImagePanel::setCaption(QString caption) {
  caption_ = std::move(caption);
  update();
}

void ImagePanel::paintEvent(QPaintEvent*) {
  QPainter p(this);
  p.fillRect(rect(), kBackground);
  const int header = fontMetrics().height() + 8;
  p.setPen(kText);
  p.drawText(QRect(8, 0, width() - 16, header), Qt::AlignVCenter | Qt::AlignLeft, title_);
  p.setPen(kMuted);
  p.drawText(QRect(8, 0, width() - 16, header), Qt::AlignVCenter | Qt::AlignRight, caption_);
  const QRect area(0, header, width(), height() - header);
  if (image_.isNull()) {
    p.drawText(area, Qt::AlignCenter, "no data");
    return;
  }
  const QSize scaled = image_.size().scaled(area.size(), Qt::KeepAspectRatio);
  const QRect target(area.x() + (area.width() - scaled.width()) / 2, area.y() + (area.height() - scaled.height()) / 2,
                     scaled.width(), scaled.height());
  p.setRenderHint(QPainter::SmoothPixmapTransform);
  p.drawImage(target, image_);
}

LatencyPlot::LatencyPlot(QWidget* parent) : QWidget(parent) { setMinimumHeight(110); }

void LatencyPlot::setSeries(std::vector<Series> series) {
  series_ = std::move(series);
  update();
}

void LatencyPlot::paintEvent(QPaintEvent*) {
  QPainter p(this);
  p.fillRect(rect(), kBackground);
  p.setRenderHint(QPainter::Antialiasing);
  const int legend = fontMetrics().height() + 6;
  const QRectF plot(36, legend + 4, width() - 44, height() - legend - 14);

  double top = 10.0;
  std::size_t samples = 2;
  for (const Series& s : series_) {
    for (double v : s.values) top = std::max(top, v);
    samples = std::max(samples, s.values.size());
  }
  // Round the axis up to 10 / 20 / 50 x 10^n ms.
  const double magnitude = std::pow(10.0, std::floor(std::log10(top)));
  for (double step : {1.0, 2.0, 5.0, 10.0}) {
    if (top <= step * magnitude) {
      top = step * magnitude;
      break;
    }
  }

  p.setPen(QPen(kMuted, 1));
  for (int i = 0; i <= 2; ++i) {
    const double y = plot.bottom() - plot.height() * i / 2.0;
    p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y));
    p.drawText(QRectF(0, y - 8, 32, 16), Qt::AlignRight | Qt::AlignVCenter, QString::number(top * i / 2.0, 'g', 3));
  }

  double x_legend = 8;
  for (const Series& s : series_) {
    if (s.values.size() >= 2) {
      QPainterPath path;
      const double dx = plot.width() / static_cast<double>(samples - 1);
      const double x0 = plot.right() - dx * static_cast<double>(s.values.size() - 1);
      for (std::size_t i = 0; i < s.values.size(); ++i) {
        const QPointF pt(x0 + dx * static_cast<double>(i),
                         plot.bottom() - plot.height() * std::min(s.values[i], top) / top);
        if (i == 0) path.moveTo(pt);
        else path.lineTo(pt);
      }
      p.setPen(QPen(s.color, 1.5));
      p.drawPath(path);
    }
    p.setPen(s.color);
    const QString label = s.name + " ms";
    p.drawText(QPointF(x_legend, legend - 4), label);
    x_legend += fontMetrics().horizontalAdvance(label) + 16;
  }
}

}  // namespace neuroslam::studio
