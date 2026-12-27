# -*- coding: utf-8 -*-
"""Entry point for TNT Ballistics Calculator Windows Desktop Application."""

from __future__ import annotations

import sys

from tnt_calc.crash_guard import configure_native_thread_limits, install_crash_handlers

configure_native_thread_limits()

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QIcon
from PySide6.QtWidgets import QApplication

from tnt_calc.profiles import get_resource_path
from tnt_calc.ui.main_window import MainWindow
from tnt_calc.ui.styles import apply_light_theme


def main() -> int:
    install_crash_handlers()
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("TNT 弹道轨迹计算器")
    app.setFont(QFont("Microsoft YaHei UI", 10))
    apply_light_theme(app)

    icon_path = get_resource_path("assets/app_icon.ico")
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
