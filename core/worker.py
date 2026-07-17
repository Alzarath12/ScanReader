from pathlib import Path
from PyQt5.QtCore import QThread, pyqtSignal
from core.processor import ImageProcessor

class ProcessingThread(QThread):
    progress = pyqtSignal(int, int)
    file_done = pyqtSignal(str, bool)
    finished = pyqtSignal(int, int)
    status = pyqtSignal(str)

    def __init__(self, input_dir, output_dir, settings):
        super().__init__()
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.settings = settings
        self._is_running = True

    def stop(self):
        self._is_running = False

    def run(self):
        extensions = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif', '*.webp')
        files = []
        for ext in extensions:
            files.extend(self.input_dir.glob(ext))
            files.extend(self.input_dir.glob(ext.upper()))
        files = sorted(set(files))

        if not files:
            self.status.emit("Нет подходящих изображений в папке.")
            self.finished.emit(0, 0)
            return

        self.output_dir.mkdir(parents=True, exist_ok=True)
        success = 0
        total = len(files)

        for idx, f in enumerate(files, 1):
            if not self._is_running:
                break
            out_path = self.output_dir / f.name
            ok = ImageProcessor.process_image(f, out_path, self.settings)
            if ok:
                success += 1
            self.progress.emit(idx, total)
            self.file_done.emit(f.name, ok)
            self.status.emit(f"Обработано {idx} из {total}")

        self.finished.emit(success, total)