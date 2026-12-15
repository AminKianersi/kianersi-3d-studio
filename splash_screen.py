# Splash Screen for Kianersi 3D Studio
# Keep the banner at: banner/Kianersi 3D Studio Banner.png
# A fallback filename is also supported (see _find_banner).

import os

from PySide6.QtCore import Qt, QTimer, QPropertyAnimation, QEasingCurve, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QDialog, QLabel, QVBoxLayout, QApplication


class SplashScreen(QDialog):
    """Centered, frameless splash screen that fades out after about 3 seconds."""

    finished = Signal()

    def __init__(self, image_path=None):
        super().__init__(None)

        base_dir = os.path.dirname(os.path.abspath(__file__))
        if image_path is None:
            image_path = self._find_banner(base_dir)

        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.SplashScreen
        )
        self.setAttribute(Qt.WA_TranslucentBackground, False)
        self.setFixedSize(1100, 620)
        self.setWindowTitle("Kianersi 3D Studio")

        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet(
            "background:#050A14; border:1px solid #08A8FF; border-radius:16px;"
        )

        pixmap = QPixmap(image_path) if image_path and os.path.isfile(image_path) else QPixmap()
        if pixmap.isNull():
            self.image_label.setText("Kianersi 3D Studio")
            self.image_label.setStyleSheet(
                "background:#050A14; color:#38D8FF; "
                "border:1px solid #08A8FF; border-radius:16px; "
                "font-size:36px; font-weight:700;"
            )
        else:
            self.image_label.setPixmap(
                pixmap.scaled(
                    self.size(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.image_label)

        self._animation = None

    @staticmethod
    def _find_banner(base_dir):
        candidates = (
            os.path.join(base_dir, "banner", "Kianersi 3D Studio_ From Image to Reality.png"),
        )
        for path in candidates:
            if os.path.isfile(path):
                return path
        return candidates[0]

    def start(self):
        screen = QApplication.primaryScreen()
        if screen:
            area = screen.availableGeometry()
            self.move(area.center() - self.rect().center())

        self.setWindowOpacity(0.0)
        self.show()
        # 0.2s fade-in + 2.4s display + 0.4s fade-out = 3.0s total.
        self._animate(
            0.0,
            1.0,
            200,
            lambda: QTimer.singleShot(2400, self.fade_out),
        )

    def fade_out(self):
        self._animate(1.0, 0.0, 400, self._finish)

    def _animate(self, start, end, duration, callback):
        self._animation = QPropertyAnimation(self, b"windowOpacity", self)
        self._animation.setDuration(duration)
        self._animation.setStartValue(start)
        self._animation.setEndValue(end)
        self._animation.setEasingCurve(QEasingCurve.InOutCubic)
        self._animation.finished.connect(callback)
        self._animation.start()

    def _finish(self):
        self.close()
        self.finished.emit()
