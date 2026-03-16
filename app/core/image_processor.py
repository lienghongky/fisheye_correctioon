import time
import numpy as np
import cv2
from PySide6.QtCore import QThread, Signal, QObject
from app.core.distortion_models import (
    method_opencv_standard,
    method_opencv_fisheye,
    method_barrel_distortion,
    method_polar_remapping,
    method_perspective_warp,
    method_defisheye_linear,
    method_sphere_perspective,
    method_sphere_stereographic,
    method_sphere_cylindrical
)

class ProcessorSignals(QObject):
    """
    Signals for the worker thread.
    """
    result_ready = Signal(object, float)  # (numpy_image, processing_time_ms)
    error = Signal(str)

class ImageProcessor(QThread):
    def __init__(self):
        super().__init__()
        self.signals = ProcessorSignals()
        self._image = None
        self._params = {}
        self._running = False
        
        # Simple Map Caching
        self._map_cache = {}
        self._max_cache_size = 5

    def set_data(self, image, params):
        """
        Update the image and parameters to process.
        """
        self._image = image if image is not None else None
        self._params = params.copy()

    def run(self):
        """
        Main runner function executed in worker thread.
        """
        if self._image is None:
            return

        try:
            start_time = time.time()
            stage1_method = self._params.get('stage1_method', 'None')
            stage2_method = self._params.get('stage2_method', 'None')
            
            # Extract Stage 1 basic params with defaults
            k1 = self._params.get('k1', 0.0)
            k2 = self._params.get('k2', 0.0)
            k3 = self._params.get('k3', 0.0)
            k4 = self._params.get('k4', 0.0)
            k7 = self._params.get('k7', 0.0)
            k8 = self._params.get('k8', 0.0)
            
            # Extract Stage 2 params with defaults
            c1 = self._params.get('c1', 0.0)
            c2 = self._params.get('c2', 0.0)
            c3 = self._params.get('c3', 0.0)
            c4 = self._params.get('c4', 0.0)
            c5 = self._params.get('c5', 0.0)
            c6 = self._params.get('c6', 0.0)
            c7_offset = self._params.get('c7', 0.0)
            c8_offset = self._params.get('c8', 0.0)
            
            fx_scale = 1.0 # default following layout removal
            fy_scale = 1.0 

            img_to_process = self._image.copy()
            
            # 0. Crop Region of Interest
            crop_rect = self._params.get('crop_rect', None)
            if crop_rect is not None:
                try:
                    h, w = img_to_process.shape[:2]
                    print(h,w)
                    rx, ry, rw, rh = crop_rect
                    print(rx,ry,rw,rh)
                    cv2.imwrite('crop_test.png',img_to_process[ry:rh, rx:rw])
                    x1 = max(0, rx)
                    y1 = max(0, ry)
                    x2 = min(w, rx + rw)
                    y2 = min(h, ry + rh)
                    print(x1,y1,x2,y2)
                    
                    if x2 > x1 and y2 > y1:
                        img_to_process = img_to_process[y1:y2, x1:x2]
                    cv2.imwrite('cropped.png',img_to_process)
                except Exception as e:
                    print("error:", e)
                    pass # fallback if tuple corrupt

            # 1. Pad to 1:1 Aspect Ratio (Square)
            if self._params.get('pad_1_1', False):
                h, w = img_to_process.shape[:2]
                if h != w:
                    max_side = max(h, w)
                    top = (max_side - h) // 2
                    bottom = max_side - h - top
                    left = (max_side - w) // 2
                    right = max_side - w - left
                    img_to_process = cv2.copyMakeBorder(
                        img_to_process, top, bottom, left, right, 
                        cv2.BORDER_CONSTANT, value=[0, 0, 0]
                    )
            # 2. Add Extra Canvas Padding
            extra_pad = int(self._params.get('canvas_padding', 0))
            if extra_pad > 0:
                img_to_process = cv2.copyMakeBorder(
                    img_to_process, extra_pad, extra_pad, extra_pad, extra_pad, 
                    cv2.BORDER_CONSTANT, value=[0, 0, 0]
                )

            # 3. Calculate Absolute Optical Center (Stage 1 uses absolute center)
            h_curr, w_curr = img_to_process.shape[:2]
            cx = w_curr / 2.0
            cy = h_curr / 2.0

            # --- STAGE 1 (Radial) ---
            img_stage1 = img_to_process.copy()
            if stage1_method != 'None':
                s1_cx = cx + k7
                s1_cy = cy + k8
                
                if stage1_method == 'OpenCV Standard':
                    img_stage1 = method_opencv_standard(img_to_process, k1, k2, k3, k4, fx_scale, fy_scale, s1_cx, s1_cy)
                elif stage1_method == 'OpenCV Fisheye':
                    img_stage1 = method_opencv_fisheye(img_to_process, k1, k2, k3, k4, fx_scale, fy_scale, s1_cx, s1_cy)
                elif stage1_method == 'Barrel Distortion':
                    img_stage1 = method_barrel_distortion(img_to_process, k1, k2, k3, k4, fx_scale, fy_scale, s1_cx, s1_cy)
                elif stage1_method == 'Polar Remapping':
                    img_stage1 = method_polar_remapping(img_to_process, k1, k2, k3, k4, fx_scale, fy_scale, s1_cx, s1_cy)
                elif stage1_method == 'Perspective Warp':
                    img_stage1 = method_perspective_warp(img_to_process, k1, k2, k3, k4, fx_scale, fy_scale, s1_cx, s1_cy)
                elif stage1_method == 'Defisheye Linear':
                    img_stage1 = method_defisheye_linear(img_to_process, k1, k2, k3, k4, fx_scale, fy_scale, s1_cx, s1_cy)

            # --- STAGE 2 (Spherical) ---
            img_stage2 = img_stage1.copy()
            if stage2_method != 'None':
                c_cx = cx + c7_offset
                c_cy = cy + c8_offset
                
                if stage2_method == 'Sphere Perspective':
                    img_stage2 = method_sphere_perspective(img_stage1, c1, c2, c3, c4, fx_scale, fy_scale, c_cx, c_cy, c5, c6)
                elif stage2_method == 'Sphere Stereographic':
                    img_stage2 = method_sphere_stereographic(img_stage1, c1, c2, c3, c4, fx_scale, fy_scale, c_cx, c_cy, c5, c6)
                elif stage2_method == 'Sphere Cylindrical':
                    img_stage2 = method_sphere_cylindrical(img_stage1, c1, c2, c3, c4, fx_scale, fy_scale, c_cx, c_cy, c5, c6)

            corrected_img = img_stage2

            elapsed_ms = (time.time() - start_time) * 1000.0
            self.signals.result_ready.emit(corrected_img, elapsed_ms)

        except Exception as e:
            self.signals.error.emit(str(e))
