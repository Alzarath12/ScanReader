#!/usr/bin/env python3
import sys
from PyQt5.QtWidgets import QApplication
from gui.main_window import MainWindow

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")  # современный стиль
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())