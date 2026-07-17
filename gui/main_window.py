import os
import cv2
from pathlib import Path
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QProgressBar,
    QGroupBox, QCheckBox, QComboBox, QSlider, QSpinBox,
    QDoubleSpinBox, QMessageBox, QStatusBar, QTabWidget,
    QRubberBand
)
from PyQt5.QtCore import Qt, QSettings, QRect
from PyQt5.QtGui import QPixmap, QImage

from core.worker import ProcessingThread
from core.processor import ImageProcessor
from utils.settings import SettingsManager

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CleanBook — автоматическая очистка сканов")
        self.setMinimumSize(950, 750)

        # Лёгкая стилизация
        self.setStyleSheet("""
            QGroupBox { font-weight: bold; border: 1px solid #aaa; border-radius: 5px; margin-top: 0.5ex; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QPushButton { padding: 5px 10px; }
            QSpinBox, QDoubleSpinBox, QComboBox { padding: 3px; }
            QSlider::groove:horizontal { height: 6px; }
            QSlider::handle:horizontal { width: 14px; }
        """)

        self.settings = SettingsManager.load_defaults()
        self.input_dir = ""
        self.output_dir = ""
        self.thread = None
        self.rubber_band = None
        self.origin = None
        self.crop_rect = None
        self.manual_crop_active = False
        self.current_image_for_crop = None

        self.init_ui()
        self.load_settings()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setSpacing(10)

        # === Верхняя панель ===
        top_panel = QHBoxLayout()
        self.btn_input = QPushButton("📂 Папка с исходниками")
        self.btn_input.clicked.connect(self.select_input)
        self.btn_output = QPushButton("📂 Папка для результатов")
        self.btn_output.clicked.connect(self.select_output)
        self.btn_run = QPushButton("▶ Запустить обработку")
        self.btn_run.clicked.connect(self.start_processing)
        self.btn_run.setEnabled(False)
        self.btn_stop = QPushButton("⏹ Остановить")
        self.btn_stop.clicked.connect(self.stop_processing)
        self.btn_stop.setEnabled(False)
        self.lbl_status = QLabel("Выберите папки и настройте параметры")
        top_panel.addWidget(self.btn_input)
        top_panel.addWidget(self.btn_output)
        top_panel.addWidget(self.btn_run)
        top_panel.addWidget(self.btn_stop)
        top_panel.addStretch()
        top_panel.addWidget(self.lbl_status)
        main_layout.addLayout(top_panel)

        # === Вкладки ===
        tabs = QTabWidget()
        main_layout.addWidget(tabs)

        # ---- Вкладка "Настройки" ----
        settings_tab = QWidget()
        settings_layout = QVBoxLayout(settings_tab)

        # --- 1. Обрезка ---
        crop_group = QGroupBox("Обрезка страницы")
        crop_layout = QVBoxLayout(crop_group)

        self.crop_check = QCheckBox("Включить автоматическую обрезку")
        self.crop_check.setChecked(True)
        self.crop_check.toggled.connect(self.on_crop_toggle)
        crop_layout.addWidget(self.crop_check)

        method_layout = QHBoxLayout()
        method_layout.addWidget(QLabel("Метод обрезки:"))
        self.crop_method_combo = QComboBox()
        self.crop_method_combo.addItems(["Стандартный (OTSU)", "Адаптивный порог", "С выпрямлением", "Canny"])
        self.crop_method_combo.currentIndexChanged.connect(self.on_crop_method_changed)
        method_layout.addWidget(self.crop_method_combo)
        method_layout.addStretch()
        crop_layout.addLayout(method_layout)

        canny_layout = QHBoxLayout()
        self.canny_check = QCheckBox("Использовать детектор Canny (вместо OTSU)")
        self.canny_check.setChecked(False)
        self.canny_check.toggled.connect(self.update_preview)
        canny_layout.addWidget(self.canny_check)
        canny_layout.addStretch()
        crop_layout.addLayout(canny_layout)

        blur_layout = QHBoxLayout()
        blur_layout.addWidget(QLabel("Размытие (kernel size):"))
        self.blur_slider = QSlider(Qt.Horizontal)
        self.blur_slider.setRange(1, 15)
        self.blur_slider.setValue(5)
        self.blur_slider.setTickInterval(2)
        self.blur_slider.valueChanged.connect(self.update_preview)
        blur_layout.addWidget(self.blur_slider)
        self.blur_label = QLabel("5")
        blur_layout.addWidget(self.blur_label)
        crop_layout.addLayout(blur_layout)

        margin_grid_layout = QHBoxLayout()
        self.margin_spins = {}
        labels = ['Сверху', 'Снизу', 'Слева', 'Справа']
        keys = ['top', 'bottom', 'left', 'right']
        for i, (label, key) in enumerate(zip(labels, keys)):
            sub_layout = QVBoxLayout()
            sub_layout.addWidget(QLabel(label))
            spin = QSpinBox()
            spin.setRange(-500, 500)
            spin.setValue(0)
            spin.valueChanged.connect(self.on_margin_changed)
            setattr(self, f'margin_{key}_spin', spin)
            self.margin_spins[key] = spin
            sub_layout.addWidget(spin)
            margin_grid_layout.addLayout(sub_layout)

        crop_layout.addLayout(margin_grid_layout)
        settings_layout.addWidget(crop_group)

        # --- 2. Коррекция перекоса и поворот ---
        deskew_group = QGroupBox("Коррекция перекоса и поворот")
        deskew_layout = QVBoxLayout(deskew_group)

        self.deskew_check = QCheckBox("Автоматическое выпрямление")
        self.deskew_check.setChecked(True)
        self.deskew_check.toggled.connect(
            lambda checked: self.update_setting('deskew_enabled', checked))
        deskew_layout.addWidget(self.deskew_check)

        deskew_method_layout = QHBoxLayout()
        deskew_method_layout.addWidget(QLabel("Метод выпрямления:"))
        self.deskew_method_combo = QComboBox()
        self.deskew_method_combo.addItems(["По контуру (minAreaRect)", "По строкам текста (Hough)"])
        self.deskew_method_combo.currentIndexChanged.connect(self.on_deskew_method_changed)
        deskew_method_layout.addWidget(self.deskew_method_combo)
        deskew_method_layout.addStretch()
        deskew_layout.addLayout(deskew_method_layout)

        order_layout = QHBoxLayout()
        self.order_check = QCheckBox("Сначала обрезка, потом поворот (в предпросмотре)")
        self.order_check.setChecked(False)
        self.order_check.toggled.connect(self.update_preview)
        order_layout.addWidget(self.order_check)
        order_layout.addStretch()
        deskew_layout.addLayout(order_layout)

        rotation_layout = QHBoxLayout()
        rotation_layout.addWidget(QLabel("Ручной поворот (градусы):"))
        self.rotation_spin = QDoubleSpinBox()
        self.rotation_spin.setRange(-180.0, 180.0)
        self.rotation_spin.setSingleStep(0.5)
        self.rotation_spin.setValue(0.0)
        self.rotation_spin.setSuffix("°")
        self.rotation_spin.valueChanged.connect(self.on_rotation_changed)
        rotation_layout.addWidget(self.rotation_spin)
        self.reset_rotation_btn = QPushButton("Сбросить")
        self.reset_rotation_btn.clicked.connect(self.reset_rotation)
        rotation_layout.addWidget(self.reset_rotation_btn)
        rotation_layout.addStretch()
        deskew_layout.addLayout(rotation_layout)

        settings_layout.addWidget(deskew_group)

        # --- 3. Осветление ---
        lighten_group = QGroupBox("Осветление страницы")
        lighten_layout = QVBoxLayout(lighten_group)

        self.lighten_check = QCheckBox("Включить осветление")
        self.lighten_check.setChecked(True)
        self.lighten_check.toggled.connect(self.on_lighten_toggle)
        lighten_layout.addWidget(self.lighten_check)

        method_layout2 = QHBoxLayout()
        method_layout2.addWidget(QLabel("Метод:"))
        self.method_combo = QComboBox()
        self.method_combo.addItems(["Гамма-коррекция", "CLAHE (убирает тени)"])
        self.method_combo.currentIndexChanged.connect(self.on_method_changed)
        method_layout2.addWidget(self.method_combo)
        method_layout2.addStretch()
        lighten_layout.addLayout(method_layout2)

        intensity_layout = QHBoxLayout()
        intensity_layout.addWidget(QLabel("Интенсивность:"))
        self.intensity_slider = QSlider(Qt.Horizontal)
        self.intensity_slider.setRange(10, 40)
        self.intensity_slider.setValue(15)
        self.intensity_slider.valueChanged.connect(self.on_intensity_changed)
        intensity_layout.addWidget(self.intensity_slider)
        self.intensity_label = QLabel("1.5")
        intensity_layout.addWidget(self.intensity_label)
        lighten_layout.addLayout(intensity_layout)

        settings_layout.addWidget(lighten_group)

        # --- 4. Улучшение качества ---
        quality_group = QGroupBox("Улучшение качества")
        quality_layout = QVBoxLayout(quality_group)

        denoise_layout = QHBoxLayout()
        self.denoise_check = QCheckBox("Шумоподавление")
        self.denoise_check.setChecked(False)
        self.denoise_check.toggled.connect(self.on_denoise_toggle)
        denoise_layout.addWidget(self.denoise_check)
        denoise_layout.addWidget(QLabel("Интенсивность:"))
        self.denoise_slider = QSlider(Qt.Horizontal)
        self.denoise_slider.setRange(0, 100)
        self.denoise_slider.setValue(50)
        self.denoise_slider.setEnabled(False)
        self.denoise_slider.valueChanged.connect(self.update_preview)
        denoise_layout.addWidget(self.denoise_slider)
        self.denoise_label = QLabel("50")
        denoise_layout.addWidget(self.denoise_label)
        quality_layout.addLayout(denoise_layout)

        sharpen_layout = QHBoxLayout()
        self.sharpen_check = QCheckBox("Повышение резкости")
        self.sharpen_check.setChecked(False)
        self.sharpen_check.toggled.connect(self.on_sharpen_toggle)
        sharpen_layout.addWidget(self.sharpen_check)
        sharpen_layout.addWidget(QLabel("Сила:"))
        self.sharpen_slider = QSlider(Qt.Horizontal)
        self.sharpen_slider.setRange(0, 50)
        self.sharpen_slider.setValue(15)
        self.sharpen_slider.setEnabled(False)
        self.sharpen_slider.valueChanged.connect(self.update_preview)
        sharpen_layout.addWidget(self.sharpen_slider)
        self.sharpen_label = QLabel("1.5")
        sharpen_layout.addWidget(self.sharpen_label)
        quality_layout.addLayout(sharpen_layout)

        auto_contrast_layout = QHBoxLayout()
        self.auto_contrast_check = QCheckBox("Автоконтраст")
        self.auto_contrast_check.setChecked(False)
        self.auto_contrast_check.toggled.connect(self.update_preview)
        auto_contrast_layout.addWidget(self.auto_contrast_check)
        auto_contrast_layout.addStretch()
        quality_layout.addLayout(auto_contrast_layout)

        binarize_layout = QHBoxLayout()
        self.binarize_check = QCheckBox("Преобразовать в Ч/Б (OTSU)")
        self.binarize_check.setChecked(False)
        self.binarize_check.toggled.connect(self.update_preview)
        binarize_layout.addWidget(self.binarize_check)
        binarize_layout.addStretch()
        quality_layout.addLayout(binarize_layout)

        settings_layout.addWidget(quality_group)
        settings_layout.addStretch()
        tabs.addTab(settings_tab, "⚙ Настройки")

        # ---- Вкладка "Предпросмотр" (компактная) ----
        preview_tab = QWidget()
        preview_layout = QVBoxLayout(preview_tab)
        preview_layout.setSpacing(5)
        preview_layout.setContentsMargins(5, 5, 5, 5)

        controls = QHBoxLayout()
        controls.setSpacing(5)

        self.btn_manual_crop = QPushButton("🖱 Ручная обрезка")
        self.btn_manual_crop.setCheckable(True)
        self.btn_manual_crop.setFixedWidth(100)
        self.btn_manual_crop.toggled.connect(self.toggle_manual_crop)
        controls.addWidget(self.btn_manual_crop)

        self.btn_reset_crop = QPushButton("↺ Сброс")
        self.btn_reset_crop.setFixedWidth(70)
        self.btn_reset_crop.clicked.connect(self.reset_manual_crop)
        controls.addWidget(self.btn_reset_crop)

        controls.addWidget(QLabel("Точный поворот:"))
        self.preview_rotation_slider = QSlider(Qt.Horizontal)
        self.preview_rotation_slider.setRange(-50, 50)
        self.preview_rotation_slider.setValue(0)
        self.preview_rotation_slider.setFixedWidth(100)
        self.preview_rotation_slider.valueChanged.connect(self.on_preview_rotation_changed)
        controls.addWidget(self.preview_rotation_slider)

        self.preview_rotation_label = QLabel("0.0°")
        self.preview_rotation_label.setFixedWidth(35)
        controls.addWidget(self.preview_rotation_label)

        controls.addStretch()
        preview_layout.addLayout(controls)

        self.preview_label = QLabel("Выберите папку с исходниками")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumHeight(400)
        self.preview_label.setStyleSheet("border: 1px solid #aaa; background: #fafafa;")
        self.preview_label.setWordWrap(True)
        self.preview_label.setMouseTracking(True)
        self.preview_label.mousePressEvent = self.on_preview_mouse_press
        self.preview_label.mouseMoveEvent = self.on_preview_mouse_move
        self.preview_label.mouseReleaseEvent = self.on_preview_mouse_release
        preview_layout.addWidget(self.preview_label)

        tabs.addTab(preview_tab, "🖼 Предпросмотр")

        # === Прогресс ===
        progress_layout = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        progress_layout.addWidget(self.progress_bar)
        self.lbl_progress = QLabel("0 / 0")
        progress_layout.addWidget(self.lbl_progress)
        main_layout.addLayout(progress_layout)

        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)
        self.statusBar.showMessage("Готов к работе")

        # Сигналы обновления предпросмотра
        self.crop_check.toggled.connect(self.update_preview)
        self.crop_method_combo.currentIndexChanged.connect(self.update_preview)
        self.canny_check.toggled.connect(self.update_preview)
        self.blur_slider.valueChanged.connect(self.update_preview)
        for key in self.margin_spins:
            self.margin_spins[key].valueChanged.connect(self.update_preview)
        self.deskew_check.toggled.connect(self.update_preview)
        self.deskew_method_combo.currentIndexChanged.connect(self.update_preview)
        self.order_check.toggled.connect(self.update_preview)
        self.rotation_spin.valueChanged.connect(self.update_preview)
        self.lighten_check.toggled.connect(self.update_preview)
        self.method_combo.currentIndexChanged.connect(self.update_preview)
        self.intensity_slider.valueChanged.connect(self.update_preview)
        self.denoise_check.toggled.connect(self.update_preview)
        self.denoise_slider.valueChanged.connect(self.update_preview)
        self.sharpen_check.toggled.connect(self.update_preview)
        self.sharpen_slider.valueChanged.connect(self.update_preview)
        self.auto_contrast_check.toggled.connect(self.update_preview)
        self.binarize_check.toggled.connect(self.update_preview)

        self.apply_settings_to_ui()

    # ================== ПРИМЕНЕНИЕ НАСТРОЕК ==================
    def apply_settings_to_ui(self):
        self.crop_check.setChecked(self.settings['crop_enabled'])
        method_map = {'standard':0, 'adaptive':1, 'perspective':2, 'canny':3}
        idx = method_map.get(self.settings.get('crop_method','standard'),0)
        self.crop_method_combo.setCurrentIndex(idx)
        self.canny_check.setChecked(self.settings.get('crop_use_canny', False))
        self.blur_slider.setValue(self.settings.get('crop_blur',5))
        self.blur_label.setText(str(self.settings.get('crop_blur',5)))
        for key in self.margin_spins:
            self.margin_spins[key].setValue(self.settings.get(f'margin_{key}',0))
        self.deskew_check.setChecked(self.settings['deskew_enabled'])
        deskew_method_map = {'contour':0, 'lines':1}
        idx_deskew = deskew_method_map.get(self.settings.get('deskew_method','contour'),0)
        self.deskew_method_combo.setCurrentIndex(idx_deskew)
        self.order_check.setChecked(self.settings.get('crop_first',False))
        self.rotation_spin.setValue(self.settings.get('rotation_angle',0.0))
        self.lighten_check.setChecked(self.settings['lighten_enabled'])
        idx2 = 0 if self.settings['lighten_method'] == 'gamma' else 1
        self.method_combo.setCurrentIndex(idx2)
        val = int(self.settings['lighten_intensity']*10)
        self.intensity_slider.setValue(val)
        self.update_intensity_label(val)
        self.denoise_check.setChecked(self.settings.get('denoise_enabled',False))
        self.denoise_slider.setValue(self.settings.get('denoise_strength',50))
        self.sharpen_check.setChecked(self.settings.get('sharpen_enabled',False))
        self.sharpen_slider.setValue(self.settings.get('sharpen_amount',15))
        self.auto_contrast_check.setChecked(self.settings.get('auto_contrast_enabled',False))
        self.binarize_check.setChecked(self.settings.get('binarize_enabled',False))
        self.denoise_slider.setEnabled(self.denoise_check.isChecked())
        self.sharpen_slider.setEnabled(self.sharpen_check.isChecked())

    # ================== ОБРАБОТЧИКИ ==================
    def update_setting(self, key, value):
        self.settings[key] = value
        self.update_preview()

    def on_crop_toggle(self, checked):
        self.settings['crop_enabled'] = checked
        self.crop_method_combo.setEnabled(checked)
        self.canny_check.setEnabled(checked)
        self.blur_slider.setEnabled(checked)
        for key in self.margin_spins:
            self.margin_spins[key].setEnabled(checked)
        self.update_preview()

    def on_crop_method_changed(self, idx):
        methods = ['standard','adaptive','perspective','canny']
        self.settings['crop_method'] = methods[idx]
        self.update_preview()

    def on_margin_changed(self):
        for key in self.margin_spins:
            self.settings[f'margin_{key}'] = self.margin_spins[key].value()
        self.update_preview()

    def on_deskew_method_changed(self, idx):
        methods = ['contour','lines']
        self.settings['deskew_method'] = methods[idx]
        self.update_preview()

    def on_rotation_changed(self, val):
        self.settings['rotation_angle'] = val
        self.preview_rotation_slider.setValue(0)
        self.update_preview()

    def reset_rotation(self):
        self.rotation_spin.setValue(0.0)
        self.preview_rotation_slider.setValue(0)

    def on_lighten_toggle(self, checked):
        self.settings['lighten_enabled'] = checked
        self.method_combo.setEnabled(checked)
        self.intensity_slider.setEnabled(checked)
        self.update_preview()

    def on_method_changed(self, idx):
        self.settings['lighten_method'] = 'gamma' if idx==0 else 'clahe'
        self.update_intensity_label(self.intensity_slider.value())
        self.update_preview()

    def on_intensity_changed(self, val):
        self.settings['lighten_intensity'] = val/10.0
        self.update_intensity_label(val)
        self.update_preview()

    def update_intensity_label(self, val):
        self.intensity_label.setText(f"{val/10.0:.1f}")

    def on_denoise_toggle(self, checked):
        self.settings['denoise_enabled'] = checked
        self.denoise_slider.setEnabled(checked)
        self.update_preview()

    def on_sharpen_toggle(self, checked):
        self.settings['sharpen_enabled'] = checked
        self.sharpen_slider.setEnabled(checked)
        self.update_preview()

    def on_preview_rotation_changed(self, val):
        angle = val/10.0
        self.preview_rotation_label.setText(f"{angle:.1f}°")
        self.settings['rotation_angle'] = self.rotation_spin.value() + angle
        self.update_preview()

    # ================== РУЧНАЯ ОБРЕЗКА ==================
    def toggle_manual_crop(self, checked):
        self.manual_crop_active = checked
        if checked:
            self.statusBar.showMessage("Нарисуйте рамку на изображении для ручной обрезки")
        else:
            self.statusBar.showMessage("Ручная обрезка отключена")
            self.reset_manual_crop()

    def reset_manual_crop(self):
        self.crop_rect = None
        if self.rubber_band:
            self.rubber_band.hide()
        self.btn_manual_crop.setChecked(False)
        self.manual_crop_active = False
        self.update_preview()

    def on_preview_mouse_press(self, event):
        if not self.manual_crop_active or self.current_image_for_crop is None:
            return
        if event.button() == Qt.LeftButton:
            self.origin = event.pos()
            if self.rubber_band is None:
                self.rubber_band = QRubberBand(QRubberBand.Rectangle, self.preview_label)
            self.rubber_band.setGeometry(QRect(self.origin, self.origin))
            self.rubber_band.show()

    def on_preview_mouse_move(self, event):
        if not self.manual_crop_active or self.origin is None:
            return
        if self.rubber_band:
            self.rubber_band.setGeometry(QRect(self.origin, event.pos()).normalized())

    def on_preview_mouse_release(self, event):
        if not self.manual_crop_active or self.origin is None:
            return
        if self.rubber_band:
            rect = self.rubber_band.geometry()
            self.rubber_band.hide()
            if rect.width() > 10 and rect.height() > 10:
                self.crop_rect = rect
                img = self.current_image_for_crop
                if img is not None:
                    h, w, _ = img.shape
                    top = rect.y()
                    bottom = h - (rect.y() + rect.height())
                    left = rect.x()
                    right = w - (rect.x() + rect.width())
                    self.margin_spins['top'].setValue(top)
                    self.margin_spins['bottom'].setValue(bottom)
                    self.margin_spins['left'].setValue(left)
                    self.margin_spins['right'].setValue(right)
                    self.statusBar.showMessage("Рамка применена, отступы обновлены")
            else:
                self.statusBar.showMessage("Рамка слишком маленькая")
            self.origin = None
            self.btn_manual_crop.setChecked(False)
            self.manual_crop_active = False

    # ================== ВЫБОР ПАПОК ==================
    def select_input(self):
        dirname = QFileDialog.getExistingDirectory(self, "Выберите папку со сканами")
        if dirname:
            self.input_dir = dirname
            self.btn_input.setText(f"📂 {os.path.basename(dirname)}")
            self.check_ready()
            self.update_preview()

    def select_output(self):
        dirname = QFileDialog.getExistingDirectory(self, "Выберите папку для сохранения")
        if dirname:
            self.output_dir = dirname
            self.btn_output.setText(f"📂 {os.path.basename(dirname)}")
            self.check_ready()

    def check_ready(self):
        ready = bool(self.input_dir and self.output_dir)
        self.btn_run.setEnabled(ready)
        self.lbl_status.setText("Готов к запуску" if ready else "Выберите обе папки")

    # ================== ПРЕДПРОСМОТР ==================
    def update_preview(self):
        if not self.input_dir:
            self.preview_label.setText("Выберите папку с исходниками")
            return
        first_img = self._find_first_image()
        if not first_img:
            self.preview_label.setText("Нет изображений")
            return
        img = cv2.imread(str(first_img))
        if img is None:
            self.preview_label.setText("Ошибка чтения")
            return
        self.current_image_for_crop = img.copy()
        temp_img = img.copy()

        rotation_angle = self.settings.get('rotation_angle',0.0)
        deskew_enabled = self.settings.get('deskew_enabled',False)
        deskew_method = self.settings.get('deskew_method','contour')
        crop_enabled = self.settings.get('crop_enabled',True)
        crop_method = self.settings.get('crop_method','standard')
        margins = {
            'top': self.settings.get('margin_top',0),
            'bottom': self.settings.get('margin_bottom',0),
            'left': self.settings.get('margin_left',0),
            'right': self.settings.get('margin_right',0),
        }
        crop_first = self.settings.get('crop_first',False)
        use_canny = self.settings.get('crop_use_canny',False)
        blur = self.settings.get('crop_blur',5)

        if crop_first:
            if crop_enabled:
                temp_img = ImageProcessor.auto_crop(temp_img, margins, crop_method, use_canny, blur)
            if rotation_angle != 0.0:
                temp_img = ImageProcessor.rotate_arbitrary(temp_img, rotation_angle)
            if deskew_enabled:
                temp_img = ImageProcessor.deskew(temp_img, deskew_method)
        else:
            if rotation_angle != 0.0:
                temp_img = ImageProcessor.rotate_arbitrary(temp_img, rotation_angle)
            if deskew_enabled:
                temp_img = ImageProcessor.deskew(temp_img, deskew_method)
            if crop_enabled:
                temp_img = ImageProcessor.auto_crop(temp_img, margins, crop_method, use_canny, blur)

        # Улучшения качества и осветление
        if self.settings.get('denoise_enabled', False):
            temp_img = ImageProcessor.denoise(temp_img, self.settings.get('denoise_strength',50))
        if self.settings.get('sharpen_enabled', False):
            temp_img = ImageProcessor.sharpen(temp_img, self.settings.get('sharpen_amount',15)/10.0)
        if self.settings.get('auto_contrast_enabled', False):
            temp_img = ImageProcessor.auto_contrast(temp_img)
        if self.settings.get('binarize_enabled', False):
            temp_img = ImageProcessor.binarize(temp_img)
        if self.settings.get('lighten_enabled', False):
            method = self.settings.get('lighten_method','gamma')
            intensity = self.settings.get('lighten_intensity',1.5)
            if method == 'gamma':
                temp_img = ImageProcessor.gamma_correction(temp_img, intensity)
            else:
                temp_img = ImageProcessor.clahe_lighten(temp_img, intensity)

        if temp_img is None:
            self.preview_label.setText("Ошибка обработки")
            return

        rgb = cv2.cvtColor(temp_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch*w
        qt_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img)
        scaled = pixmap.scaled(self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview_label.setPixmap(scaled)

    def _find_first_image(self):
        exts = ('*.jpg','*.jpeg','*.png','*.bmp','*.tiff','*.tif','*.webp')
        for ext in exts:
            files = list(Path(self.input_dir).glob(ext)) + list(Path(self.input_dir).glob(ext.upper()))
            if files:
                return files[0]
        return None

    # ================== ЗАПУСК ОБРАБОТКИ ==================
    def start_processing(self):
        if self.thread and self.thread.isRunning():
            return
        settings = {
            'crop_enabled': self.crop_check.isChecked(),
            'crop_method': ['standard','adaptive','perspective','canny'][self.crop_method_combo.currentIndex()],
            'crop_use_canny': self.canny_check.isChecked(),
            'crop_blur': self.blur_slider.value(),
            'margin_top': self.margin_spins['top'].value(),
            'margin_bottom': self.margin_spins['bottom'].value(),
            'margin_left': self.margin_spins['left'].value(),
            'margin_right': self.margin_spins['right'].value(),
            'deskew_enabled': self.deskew_check.isChecked(),
            'deskew_method': ['contour','lines'][self.deskew_method_combo.currentIndex()],
            'crop_first': False,  # не используется в процессе, только предпросмотр
            'rotation_angle': self.rotation_spin.value(),
            'lighten_enabled': self.lighten_check.isChecked(),
            'lighten_method': 'gamma' if self.method_combo.currentIndex()==0 else 'clahe',
            'lighten_intensity': self.intensity_slider.value()/10.0,
            'denoise_enabled': self.denoise_check.isChecked(),
            'denoise_strength': self.denoise_slider.value(),
            'sharpen_enabled': self.sharpen_check.isChecked(),
            'sharpen_amount': self.sharpen_slider.value()/10.0,
            'auto_contrast_enabled': self.auto_contrast_check.isChecked(),
            'binarize_enabled': self.binarize_check.isChecked(),
        }
        self.thread = ProcessingThread(self.input_dir, self.output_dir, settings)
        self.thread.progress.connect(self.update_progress)
        self.thread.finished.connect(self.on_finished)
        self.thread.status.connect(self.lbl_status.setText)
        self.btn_run.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress_bar.setValue(0)
        self.lbl_progress.setText("0 / 0")
        self.statusBar.showMessage("Обработка запущена...")
        self.thread.start()

    def stop_processing(self):
        if self.thread and self.thread.isRunning():
            self.thread.stop()
            self.btn_stop.setEnabled(False)
            self.statusBar.showMessage("Остановка...")

    def update_progress(self, current, total):
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)
        self.lbl_progress.setText(f"{current} / {total}")

    def on_finished(self, success, total):
        self.btn_run.setEnabled(True)
        self.btn_stop.setEnabled(False)
        if total == 0:
            msg = "Нет файлов"
        else:
            msg = f"Готово: {success} из {total}"
        QMessageBox.information(self, "Завершено", msg)
        self.statusBar.showMessage(msg)

    # ================== СОХРАНЕНИЕ НАСТРОЕК ==================
    def load_settings(self):
        qs = QSettings("CleanBook", "Settings")
        self.settings['crop_enabled'] = qs.value('crop_enabled', True, type=bool)
        self.settings['crop_method'] = qs.value('crop_method', 'standard', type=str)
        self.settings['crop_use_canny'] = qs.value('crop_use_canny', False, type=bool)
        self.settings['crop_blur'] = qs.value('crop_blur', 5, type=int)
        for key in ['top','bottom','left','right']:
            self.settings[f'margin_{key}'] = qs.value(f'margin_{key}', 0, type=int)
        self.settings['deskew_enabled'] = qs.value('deskew_enabled', True, type=bool)
        self.settings['deskew_method'] = qs.value('deskew_method', 'contour', type=str)
        self.settings['crop_first'] = qs.value('crop_first', False, type=bool)
        self.settings['rotation_angle'] = qs.value('rotation_angle', 0.0, type=float)
        self.settings['lighten_enabled'] = qs.value('lighten_enabled', True, type=bool)
        self.settings['lighten_method'] = qs.value('lighten_method', 'gamma', type=str)
        self.settings['lighten_intensity'] = qs.value('lighten_intensity', 1.5, type=float)
        self.settings['denoise_enabled'] = qs.value('denoise_enabled', False, type=bool)
        self.settings['denoise_strength'] = qs.value('denoise_strength', 50, type=int)
        self.settings['sharpen_enabled'] = qs.value('sharpen_enabled', False, type=bool)
        self.settings['sharpen_amount'] = qs.value('sharpen_amount', 15, type=int)
        self.settings['auto_contrast_enabled'] = qs.value('auto_contrast_enabled', False, type=bool)
        self.settings['binarize_enabled'] = qs.value('binarize_enabled', False, type=bool)
        self.apply_settings_to_ui()

    def closeEvent(self, event):
        qs = QSettings("CleanBook", "Settings")
        qs.setValue('crop_enabled', self.settings['crop_enabled'])
        qs.setValue('crop_method', self.settings['crop_method'])
        qs.setValue('crop_use_canny', self.settings['crop_use_canny'])
        qs.setValue('crop_blur', self.settings['crop_blur'])
        for key in ['top','bottom','left','right']:
            qs.setValue(f'margin_{key}', self.settings[f'margin_{key}'])
        qs.setValue('deskew_enabled', self.settings['deskew_enabled'])
        qs.setValue('deskew_method', self.settings['deskew_method'])
        qs.setValue('crop_first', self.settings['crop_first'])
        qs.setValue('rotation_angle', self.settings['rotation_angle'])
        qs.setValue('lighten_enabled', self.settings['lighten_enabled'])
        qs.setValue('lighten_method', self.settings['lighten_method'])
        qs.setValue('lighten_intensity', self.settings['lighten_intensity'])
        qs.setValue('denoise_enabled', self.settings['denoise_enabled'])
        qs.setValue('denoise_strength', self.settings['denoise_strength'])
        qs.setValue('sharpen_enabled', self.settings['sharpen_enabled'])
        qs.setValue('sharpen_amount', self.settings['sharpen_amount'])
        qs.setValue('auto_contrast_enabled', self.settings['auto_contrast_enabled'])
        qs.setValue('binarize_enabled', self.settings['binarize_enabled'])
        if self.thread and self.thread.isRunning():
            self.thread.stop()
            self.thread.wait()
        event.accept()