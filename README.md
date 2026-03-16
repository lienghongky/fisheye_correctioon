# Manual Fisheye Correction Tool

A Python desktop application for real-time interactive tuning of fisheye lens distortion parameters using **PySide6** and **OpenCV**. 

Perfect for processing footage or photos where camera calibration files (e.g., matrix, coefficients) are unavailable.

---

## 🚀 Features

-   **Real-time Preview**: Fast processing with worker threads ensures smooth slider updates.
-   **5 Distortion Methods**: Switch between native OpenCV solvers or custom models.
-   **Grid Overlay Overlay**: Toggle visualization to verify straight lines Alignment easily.
-   **Presets Support**: Save/Load tuned setups to JSON configuration files instantly.
-   **Side-by-side View**: Compare original vs corrected preview interactively.

---

## 🛠️ Installation

1.  Clone/Extract project.
2.  Install required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

---

## 💻 Usage

1.  Run the application:
    ```bash
    python app/main.py
    ```
2.  Click **Open Image** and select `test_distorted.png` (or any wider view photograph).
3.  Adjust **Distortion Parameters sliders**:
    *   **K1 / K2**: Primary bending multipliers. Move slider left/right for concave/convex corrections.
    *   **Focal Scale**: Helps scaling zoom factoring crops.
    *   **Center Offset**: Shift optical centers if distortion is skewed.
4.  Switch **Correction Method** in dropdown to compare model math behaviors.

---

## 🔬 Distortion Theory Recap

Distortion occurs when light rays travel through spherical lens matrices non-linearly. We use inverse-mapping matrices arrays back to coordinate positions:

### 1. OpenCV Standard (Pinhole Model)
Fits models assuming parameters like radial offset vectors match pinhole projections with slight bends $x_{dist} = x(1 + k1 r^2 + k2 r^4)$. Ideal for typical wide lenses.

### 2. OpenCV Fisheye (Equiangular)
Model representation maps mapping directly proportional angle lengths $\theta$ instead of radial coordinates distance: $\theta_d = \theta(1 + k1 \theta^2 + k2 \theta^4)$. Ideal for extreme $>120^\circ$ views.

### 3. Custom Barrel (Radial Model)
Fully transparent implementation utilizing map functions multiplying normalized euclidean vectors grids radius expansions coordinates manually $1 + k1r^2 + k2r^4 + k3r^6$.

### 4. Polar Remapping
Experimental mode converting coordinates to angle and radius space adjusting scalar offsets independently before reconstructing xy pairs.

---

## 📂 Project Structure

```text
├── app/
│   ├── main.py                # App entry-point
│   ├── core/
│   │   ├── distortion_models.py # Math formula implementations
│   │   └── image_processor.py   # Multi-threading managers
│   ├── ui/
│   │   ├── main_window.py       # Main view controller
│   │   └── controls_panel.py    # Sidebar controls
│   └── utils/
│       └── generate_test_image.py # Synthetic sample generator
├── requirements.txt
└── test_distorted.png        # Sample test image
```



# technical notes

You are doing:

**fisheye** $\rightarrow$ **rectilinear**

But apps do:

**fisheye** $\rightarrow$ **sphere** $\rightarrow$ **stereographic/perspective**

So OpenCV tries to force a $180^\circ$ world into a flat camera.

Impossible without distortion.

next step will do projection 
