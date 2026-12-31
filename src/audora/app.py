"""Start the AUDORA window."""
from __future__ import annotations

import sys


def main() -> int:
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from audora.assets import logo_path

    from audora.ui.controller import AppController
    from audora.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setWindowIcon(QIcon(str(logo_path())))
    controller = AppController()
    window = MainWindow(controller)
    window.show()
    try:
        return app.exec()
    finally:
        controller.close()
