"""Start the AUDORA window."""
from __future__ import annotations

import sys


def main() -> int:
    from PySide6.QtWidgets import QApplication

    from audora.ui.controller import AppController
    from audora.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    controller = AppController()
    window = MainWindow(controller)
    window.show()
    try:
        return app.exec()
    finally:
        controller.close()
