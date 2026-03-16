import os
import json
import cv2
import numpy as np
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QSplitter, 
    QLabel, QPushButton, QFileDialog, QStyle, QCheckBox, QStatusBar,
    QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QGraphicsRectItem
)
from PySide6.QtCore import Qt, QSize, Signal, QRectF
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QBrush

from app.ui.controls_panel import ControlsPanel
from app.core.image_processor import ImageProcessor

class ImageGraphicsView(QGraphicsView):
    """
    Subclass of QGraphicsView that supports zooming, panning, grid overlay, and bounding box cropping.
    """
    crop_area_selected = Signal(object) # Emit [x, y, w, h] in ORIGINAL image coordinates

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        
        self.pixmap_item = QGraphicsPixmapItem()
        self.scene.addItem(self.pixmap_item)
        
        self.show_grid = False
        self.grid_size = 40
        
        self.enable_crop_selection = False
        self.start_scene_pos = None
        self.crop_item = None # Overlay box
        
        self.setBackgroundBrush(QBrush(QColor(25, 25, 25)))
        self.setRenderHint(QPainter.Antialiasing)
        
        # Interactive drags default
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

    def setPixmap(self, pixmap):
        self.pixmap_item.setPixmap(pixmap)
        self.scene.setSceneRect(QRectF(pixmap.rect()))
        self.fitInView(self.pixmap_item, Qt.KeepAspectRatio)

    def pixmap(self):
        # Compatibility helper
        return self.pixmap_item.pixmap()

    def setText(self, text):
         # Compatibility helper for initial placeholders
         pass

    def set_grid_enabled(self, enabled):
        self.show_grid = enabled
        self.viewport().update()

    def set_crop_selection_enabled(self, enabled):
        self.enable_crop_selection = enabled
        if enabled:
            self.setDragMode(QGraphicsView.NoDrag)
        else:
            self.setDragMode(QGraphicsView.ScrollHandDrag)
            if self.crop_item:
                self.scene.removeItem(self.crop_item)
                self.crop_item = None

    def wheelEvent(self, event):
        zoom_factor = 1.25
        if event.angleDelta().y() < 0:
            zoom_factor = 1 / zoom_factor
        self.scale(zoom_factor, zoom_factor)

    def mousePressEvent(self, event):
        if self.enable_crop_selection and event.button() == Qt.LeftButton:
            pos = self.mapToScene(event.position().toPoint())
            self.start_scene_pos = pos
            if self.crop_item:
                self.scene.removeItem(self.crop_item)
                self.crop_item = None
            self.crop_item = QGraphicsRectItem()
            pen = QPen(QColor(255, 0, 0, 200), 2, Qt.DashLine)
            self.crop_item.setPen(pen)
            self.scene.addItem(self.crop_item)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.enable_crop_selection and self.start_scene_pos and self.crop_item:
            pos = self.mapToScene(event.position().toPoint())
            x = min(self.start_scene_pos.x(), pos.x())
            y = min(self.start_scene_pos.y(), pos.y())
            w = abs(self.start_scene_pos.x() - pos.x())
            h = abs(self.start_scene_pos.y() - pos.y())
            self.crop_item.setRect(QRectF(x, y, w, h))
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.enable_crop_selection and event.button() == Qt.LeftButton and self.start_scene_pos:
            if self.crop_item:
                rect = self.crop_item.rect()
                img_w = self.pixmap_item.pixmap().width()
                img_h = self.pixmap_item.pixmap().height()
                
                rx = max(0, min(img_w, int(rect.x())))
                ry = max(0, min(img_h, int(rect.y())))
                rw = max(0, min(img_w - rx, int(rect.width())))
                rh = max(0, min(img_h - ry, int(rect.height())))
                if rw > 10 and rh > 10:
                    self.crop_area_selected.emit([rx, ry, rw, rh])
            self.start_scene_pos = None
        else:
            super().mouseReleaseEvent(event)

    def drawForeground(self, painter, rect):
        if self.show_grid and not self.pixmap_item.pixmap().isNull():
            pen = QPen(QColor(0, 255, 0, 80))
            painter.setPen(pen)
            
            s_rect = self.sceneRect()
            left = int(s_rect.left())
            right = int(s_rect.right())
            top = int(s_rect.top())
            bottom = int(s_rect.bottom())
            
            for x in range(left, right, self.grid_size):
                painter.drawLine(x, top, x, bottom)
            for y in range(top, bottom, self.grid_size):
                painter.drawLine(left, y, right, y)

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Manual Fisheye Correction Tool")
        self.resize(1200, 800)
        
        # Data
        self.original_cv_image = None
        self.corrected_cv_image = None
        
        # Worker
        self.processor = ImageProcessor()
        self.processor.signals.result_ready.connect(self.on_process_finished)
        self.processor.signals.error.connect(self.on_process_error)
        
        self.init_ui()
        self.apply_stylesheet()

    def init_ui(self):
        # Tools layout top bar
        top_bar = QHBoxLayout()
        self.load_btn = QPushButton("Open Image")
        self.load_btn.clicked.connect(self.load_image)
        
        self.grid_chk = QCheckBox("Show Grid")
        self.grid_chk.stateChanged.connect(self.toggle_grid)
        
        self.crop_chk = QCheckBox("Enable Crop Selection")
        self.crop_chk.stateChanged.connect(self.toggle_crop)
        
        self.reset_btn = QPushButton("Reset All")
        self.reset_btn.clicked.connect(self.reset_all)
        
        top_bar.addWidget(self.load_btn)
        top_bar.addWidget(self.grid_chk)
        top_bar.addWidget(self.crop_chk)
        top_bar.addWidget(self.reset_btn)
        top_bar.addStretch()

        # Core View Layout: Left, Center, Right
        center_widget = QWidget()
        # Core View Layout: Top (Splitter), Bottom (Controls)
        main_layout = QVBoxLayout(center_widget)
        
        # Splitter for adjustable sizes
        splitter = QSplitter(Qt.Horizontal)
        
        self.original_view = ImageGraphicsView()
        self.original_view.setText("No image loaded")
        self.original_view.crop_area_selected.connect(self.on_crop_selected)
        
        self.corrected_view = ImageGraphicsView()
        self.corrected_view.setText("Corrected Preview")
        
        from PySide6.QtWidgets import QFrame
        
        # Wrap views in styled frames for viewport effect
        left_group = QFrame()
        left_group.setObjectName("viewport_frame")
        left_layout = QVBoxLayout(left_group)
        left_layout.setContentsMargins(0, 0, 0, 0)
        
        left_title = QLabel("Original Image")
        left_title.setObjectName("viewport_title")
        left_title.setAlignment(Qt.AlignCenter)
        left_title.setFixedHeight(25)
        
        left_layout.addWidget(left_title)
        left_layout.addWidget(self.original_view)
        
        right_group = QFrame()
        right_group.setObjectName("viewport_frame")
        right_layout = QVBoxLayout(right_group)
        right_layout.setContentsMargins(0, 0, 0, 0)
        
        right_title = QLabel("Corrected Image")
        right_title.setObjectName("viewport_title")
        right_title.setAlignment(Qt.AlignCenter)
        right_title.setFixedHeight(25)
        
        right_layout.addWidget(right_title)
        right_layout.addWidget(self.corrected_view)

        splitter.addWidget(left_group)
        splitter.addWidget(right_group)
        
        # Bottom Control Panel
        self.controls_panel = ControlsPanel()
        self.controls_panel.parameters_changed.connect(self.trigger_processing)
        self.controls_panel.preset_requested.connect(self.handle_presets)

        main_layout.addWidget(splitter, 7) # 7/10 height weighting
        main_layout.addWidget(self.controls_panel, 3) # 3/10 height

        # Combine items
        v_layout = QVBoxLayout()
        v_layout.addLayout(top_bar)
        v_layout.addWidget(center_widget)
        
        container = QWidget()
        container.setLayout(v_layout)
        self.setCentralWidget(container)

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Ready")

    def load_image(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if file_name:
            # Read BGR from opencv
            self.original_cv_image = cv2.imread(file_name)
            if self.original_cv_image is not None:
                self.show_cv_image(self.original_cv_image, self.original_view)
                self.trigger_processing({}) # initial processing with defaults

    def reset_all(self):
        """
        Clears crop areas and resets ControlPanel sliders to defaults values.
        """
        self.current_crop_rect = None
        if hasattr(self, 'crop_chk'):
            self.crop_chk.setChecked(False)
        self.controls_panel.reset_parameters()
        self.trigger_processing()

    def trigger_processing(self, params=None):
        if self.original_cv_image is None:
            return
            
        if params is None or len(params) == 0:
            params = self.controls_panel.get_parameters()
            
        # Add interactive crop rect if selection active
        if hasattr(self, 'current_crop_rect') and self.current_crop_rect:
            params['crop_rect'] = self.current_crop_rect

        # Give worker standard params
        self.processor.set_data(self.original_cv_image, params)
        if not self.processor.isRunning():
            self.processor.start()

    def toggle_crop(self, state):
        is_checked = state == Qt.CheckState.Checked.value
        self.original_view.set_crop_selection_enabled(is_checked)
        if not is_checked:
            self.current_crop_rect = None
            self.trigger_processing() # reset

    def on_crop_selected(self, rect_coords):
        self.current_crop_rect = rect_coords
        self.trigger_processing()

    def on_process_finished(self, corrected_img, elapsed_ms):
        self.corrected_cv_image = corrected_img
        self.show_cv_image(self.corrected_cv_image, self.corrected_view)
        self.status.showMessage(f"Processing time: {elapsed_ms:.2f} ms")

    def on_process_error(self, message):
        self.status.showMessage(f"Error: {message}")

    def show_cv_image(self, img, view_label):
        """
        Converts OpenCV BGR image to QPixmap and displays it.
        """
        if img is None:
            return
        # Convert BGR to RGB
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_img.shape
        bytes_per_line = ch * w
        
        q_img = QImage(rgb_img.data, w, h, bytes_per_line, QImage.Format_RGB888)
        view_label.setPixmap(QPixmap.fromImage(q_img))

    def toggle_grid(self, state):
        is_checked = state == Qt.CheckState.Checked.value
        self.original_view.set_grid_enabled(is_checked)
        self.corrected_view.set_grid_enabled(is_checked)

    def handle_presets(self, action):
        if action == 'save':
            file_name, _ = QFileDialog.getSaveFileName(self, "Save Preset", "", "JSON (*.json)")
            if file_name:
                params = self.controls_panel.get_parameters()
                with open(file_name, 'w') as f:
                    json.dump(params, f, indent=4)
                self.status.showMessage(f"Preset saved to {os.path.basename(file_name)}")
        elif action == 'load':
            file_name, _ = QFileDialog.getOpenFileName(self, "Load Preset", "", "JSON (*.json)")
            if file_name:
                with open(file_name, 'r') as f:
                    params = json.load(f)
                self.controls_panel.set_parameters(params)
                self.status.showMessage(f"Preset loaded from {os.path.basename(file_name)}")

    def apply_stylesheet(self):
        """
        Dark theme stylesheet.
        """
        dark_stylesheet = """
        QMainWindow, QWidget {
            background-color: #1e1e1e;
            color: #ffffff;
        }
        QLabel, QCheckBox {
            color: #ffffff;
            background-color: transparent;
        }
        #viewport_frame {
            border: 2px solid #2a2a2a;
            border-radius: 8px;
            background-color: #151515;
        }
        #viewport_title {
            color: #61afef;
            font-size: 13px;
            font-weight: bold;
            background-color: #222222;
            padding: 2px;
            border-bottom: 2px solid #2a2a2a;
        }
        QGroupBox {
            border: 1px solid #333333;
            border-radius: 8px;
            margin-top: 15px;
            font-weight: bold;
            color: #61afef;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            subcontrol-position: top center;
            padding: 0 5px;
            background-color: #1e1e1e;
        }
        QComboBox, QSlider, QPushButton {
            border: 1px solid #444444;
            border-radius: 4px;
            padding: 5px;
            background-color: #252526;
            color: #ffffff;
        }
        QPushButton:hover {
            background-color: #4CAF50;
        }
        QSlider::groove:horizontal {
            border: 1px solid #444444;
            height: 8px;
            background: #252526;
            border-radius: 4px;
        }
        QSlider::handle:horizontal {
            background: #61afef;
            border: 1px solid #555555;
            width: 18px;
            margin: -5px 0;
            border-radius: 9px;
        }
        """
        self.setStyleSheet(dark_stylesheet)
