from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, 
    QComboBox, QSlider, QLabel, QPushButton, QGroupBox, QSpacerItem, QSizePolicy, QCheckBox
)
from PySide6.QtCore import Qt, Signal

class ControlsPanel(QWidget):
    """
    Panel containing sliders and method selector to tune params.
    """
    parameters_changed = Signal(dict)
    preset_requested = Signal(str) # 'save' or 'load'

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(5, 5, 5, 5)
        
        self.sliders = {}
        
        # --- COLUMN 1: STAGE 1 (Radial) ---
        stage1_group = QGroupBox("Stage 1: Radial Correction")
        stage1_layout = QVBoxLayout(stage1_group)
        
        self.stage1_combo = QComboBox()
        self.stage1_combo.addItems([
            "None", "OpenCV Standard", "OpenCV Fisheye", "Barrel Distortion",
            "Polar Remapping", "Perspective Warp", "Defisheye Linear"
        ])
        self.stage1_combo.currentIndexChanged.connect(self.on_changed)
        stage1_layout.addWidget(QLabel("Method:"))
        stage1_layout.addWidget(self.stage1_combo)
        
        # Double Column Sub-layout for Stage 1
        s1_sub_layout = QHBoxLayout()
        
        # 1A: Left
        s1_left_form = QFormLayout()
        s1_left_defs = [
            ("k1:", "k1", -4000, 4000, 0, 2000.0),
            ("k2:", "k2", -4000, 4000, 0, 2000.0),
            ("k3:", "k3", -4000, 4000, 0, 2000.0),
        ]
        self.create_sliders(s1_left_defs, s1_left_form)
        s1_sub_layout.addLayout(s1_left_form)
        
        # 1B: Right
        s1_right_form = QFormLayout()
        s1_right_defs = [
            ("k4:", "k4", -4000, 4000, 0, 2000.0),
            ("k7(Center X):", "k7", -500, 500, 0, 1.0),
            ("k8(Center Y):", "k8", -500, 500, 0, 1.0),
        ]
        self.create_sliders(s1_right_defs, s1_right_form)
        s1_sub_layout.addLayout(s1_right_form)
        
        stage1_layout.addLayout(s1_sub_layout)
        stage1_layout.addStretch()
        
        # --- COLUMN 2: STAGE 2 (Spherical) ---
        stage2_group = QGroupBox("Stage 2: Spherical Projection")
        stage2_layout = QVBoxLayout(stage2_group)
        
        self.stage2_combo = QComboBox()
        self.stage2_combo.addItems([
            "None", "Sphere Perspective", "Sphere Stereographic", "Sphere Cylindrical"
        ])
        self.stage2_combo.currentIndexChanged.connect(self.on_changed)
        stage2_layout.addWidget(QLabel("Method:"))
        stage2_layout.addWidget(self.stage2_combo)
        
        # Double Column Sub-layout
        s2_sub_layout = QHBoxLayout()
        
        # 2A: Left
        s2_left_form = QFormLayout()
        s2_left_defs = [
            ("c1(FOV):", "c1", 10, 3600, 900, 10.0),
            ("c2(ZOOM):", "c2", 0.0001, 1000, 100, 100.0),
            ("c3(YAW):", "c3", -1800, 1800, 0, 10.0),
            ("c4(PITCH):", "c4", -1800, 1800, 0, 10.0),
        ]
        self.create_sliders(s2_left_defs, s2_left_form)
        s2_sub_layout.addLayout(s2_left_form)
        
        # 2B: Right
        s2_right_form = QFormLayout()
        s2_right_defs = [
            ("c5(ROLL):", "c5", -1800, 1800, 0, 10.0),
            ("c6(Lens):", "c6", -4000, 4000, 0, 2000.0),
            ("c7(Center X):", "c7", -500, 500, 0, 1.0),
            ("c8(Center Y):", "c8", -500, 500, 0, 1.0),
        ]
        self.create_sliders(s2_right_defs, s2_right_form)
        s2_sub_layout.addLayout(s2_right_form)
        
        stage2_layout.addLayout(s2_sub_layout)
        stage2_layout.addStretch()
        
        # --- COLUMN 3: CANVAS & ACTIONS ---
        stage3_group = QGroupBox("Canvas / Actions")
        stage3_layout = QVBoxLayout(stage3_group)
        
        self.pad_11_chk = QCheckBox("Pad to 1:1 (Square)")
        self.pad_11_chk.stateChanged.connect(self.on_changed)
        
        self.canvas_pad_slider = QSlider(Qt.Horizontal)
        self.canvas_pad_slider.setRange(0, 500)
        self.canvas_pad_slider.setValue(0)
        self.canvas_pad_slider.setTracking(True)
        self.canvas_pad_slider.valueChanged.connect(self.on_changed)
        
        val_lbl = QLabel("0 px")
        self.canvas_pad_slider.valueChanged.connect(lambda v, lbl=val_lbl: lbl.setText(f"{v} px"))
        
        pad_row = QHBoxLayout()
        pad_row.addWidget(self.canvas_pad_slider)
        pad_row.addWidget(val_lbl)
        
        stage3_layout.addWidget(self.pad_11_chk)
        stage3_layout.addWidget(QLabel("Extra Canvas Padding:"))
        stage3_layout.addLayout(pad_row)
        stage3_layout.addSpacing(20)
        
        self.load_btn = QPushButton("Load Preset")
        self.save_btn = QPushButton("Save Preset")
        self.load_btn.clicked.connect(lambda: self.preset_requested.emit("load"))
        self.save_btn.clicked.connect(lambda: self.preset_requested.emit("save"))
        
        stage3_layout.addWidget(self.load_btn)
        stage3_layout.addWidget(self.save_btn)
        stage3_layout.addStretch()
        stage3_group.setFixedWidth(220)
        
        # Assemble
        main_layout.addWidget(stage1_group, 3)
        main_layout.addWidget(stage2_group, 4)
        main_layout.addWidget(stage3_group, 0)

    def create_sliders(self, defs, layout):
        for label_text, key, min_val, max_val, def_val, factor in defs:
            slider = QSlider(Qt.Horizontal)
            slider.setRange(min_val, max_val)
            slider.setValue(def_val)
            slider.setTracking(True)
            
            value_label = QLabel(f"{def_val / factor:.3f}")
            # min width to avoid layout shifting on character lengths
            value_label.setMinimumWidth(50) 
            
            slider.valueChanged.connect(lambda v, lbl=value_label, f=factor: lbl.setText(f"{v/f:.3f}"))
            slider.valueChanged.connect(self.on_changed)
            
            self.sliders[key] = {
                'widget': slider,
                'factor': factor,
                'default': def_val
            }
            
            h_layout = QHBoxLayout()
            h_layout.addWidget(slider)
            h_layout.addWidget(value_label)
            
            layout.addRow(label_text, h_layout)

    def reset_parameters(self):
        """
        Resets all sliders & checkboxes to default positions.
        """
        for config in self.sliders.values():
            config['widget'].setValue(config['default'])
        if hasattr(self, 'pad_11_chk'):
            self.pad_11_chk.setChecked(False)
        if hasattr(self, 'canvas_pad_slider'):
            self.canvas_pad_slider.setValue(0)
        self.on_changed()

    def on_changed(self):
        """
        Gathers sliders values and emits a dictionary.
        """
        params = self.get_parameters()
        self.parameters_changed.emit(params)

    def get_parameters(self):
        """
        Helper method to get current dictionary directly.
        """
        params = {
            'stage1_method': self.stage1_combo.currentText(),
            'stage2_method': self.stage2_combo.currentText(),
            'pad_1_1': self.pad_11_chk.isChecked(),
            'canvas_padding': self.canvas_pad_slider.value()
        }
        for key, config in self.sliders.items():
            params[key] = config['widget'].value() / config['factor']
        return params

    def set_parameters(self, params):
        """
        Setting parameters from preset.
        """
        self.blockSignals(True)
        
        if 'stage1_method' in params:
            index = self.stage1_combo.findText(params['stage1_method'])
            if index >= 0:
                self.stage1_combo.setCurrentIndex(index)
                
        if 'stage2_method' in params:
            index = self.stage2_combo.findText(params['stage2_method'])
            if index >= 0:
                self.stage2_combo.setCurrentIndex(index)
                
        if 'pad_1_1' in params:
            self.pad_11_chk.setChecked(params['pad_1_1'])
            
        if 'canvas_padding' in params:
            self.canvas_pad_slider.setValue(int(params['canvas_padding']))

        for key, config in self.sliders.items():
            if key in params:
                config['widget'].setValue(int(params[key] * config['factor']))
                
        self.blockSignals(False)
        self.on_changed() # trigger single update
