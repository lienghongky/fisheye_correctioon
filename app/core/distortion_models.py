import cv2
import numpy as np

def get_k_matrix(width, height, focal_scale_x=1.0, focal_scale_y=1.0, cx=None, cy=None):
    """
    Construct camera matrix K based on dimensions, multipliers and absolute center.
    """
    fx = width * focal_scale_x
    fy = height * focal_scale_y
    if cx is None:
        cx = width / 2.0
    if cy is None:
        cy = height / 2.0
    return np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=np.float32)

def method_opencv_standard(img, k1, k2, k3, k4, fx_scale, fy_scale, cx, cy, k5=0, k6=0):
    """
    Method 1: OpenCV Standard Undistort (Pinhole Model)
    """
    h, w = img.shape[:2]
    K = get_k_matrix(w, h, fx_scale, fy_scale, cx, cy)
    D = np.array([k1, k2, 0, 0, k3], dtype=np.float32)
    
    # Use direct transparent K to map 1:1 and let out-of-bounds land on padded spaces
    new_K = K.copy()
    return cv2.undistort(img, K, D, None, new_K)

def method_opencv_fisheye(img, k1, k2, k3, k4, fx_scale, fy_scale, cx, cy, k5=0, k6=0):
    """
    Method 2: OpenCV Fisheye Model
    """
    h, w = img.shape[:2]
    K = get_k_matrix(w, h, fx_scale, fy_scale, cx, cy)
    D = np.array([k1, k2, k3, k4], dtype=np.float32)
    
    # Output Camera Matrix center forced to adaptive fit if needed, but staying absolute solves skew
    new_K = K.copy() 
    # Use center of current frame for the Output image to avoid cropping out-of-bounds
    new_K[0, 2] = w / 2.0 
    new_K[1, 2] = h / 2.0
    
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), new_K, (w, h), cv2.CV_32FC1)
    return cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR)

def method_barrel_distortion(img, k1, k2, k3, k4, fx_scale, fy_scale, cx, cy, k5=0, k6=0):
    """
    Method 3: Barrel Distortion Approximation (Custom Radial Model)
    """
    h, w = img.shape[:2]
    K = get_k_matrix(w, h, fx_scale, fy_scale, cx, cy)
    fx = K[0, 0]
    fy = K[1, 1]
    cx_val = K[0, 2]
    cy_val = K[1, 2]
    
    grid_u, grid_v = np.meshgrid(np.arange(w), np.arange(h))
    x = (grid_u - cx_val) / fx
    y = (grid_v - cy_val) / fy
    r2 = x*x + y*y
    
    factor = 1.0 + k1 * r2 + k2 * (r2**2) + k3 * (r2**3) + k4 * (r2**4)
    x_distorted = x * factor
    y_distorted = y * factor
    
    u_distorted = fx * x_distorted + cx_val
    v_distorted = fy * y_distorted + cy_val
    return cv2.remap(img, u_distorted.astype(np.float32), v_distorted.astype(np.float32), interpolation=cv2.INTER_LINEAR)

def method_polar_remapping(img, k1, k2, k3, k4, fx_scale, fy_scale, cx, cy, k5=0, k6=0):
    """
    Method 4: Polar Remapping
    """
    h, w = img.shape[:2]
    K = get_k_matrix(w, h, fx_scale, fy_scale, cx, cy)
    fx = K[0, 0]
    fy = K[1, 1]
    cx_val = K[0, 2]
    cy_val = K[1, 2]
    
    grid_u, grid_v = np.meshgrid(np.arange(w), np.arange(h))
    x = (grid_u - cx_val) / fx
    y = (grid_v - cy_val) / fy
    r = np.sqrt(x*x + y*y)
    theta = np.arctan2(y, x)
    
    r_prime = r * (1.0 + k1 * r)
    x_distorted = r_prime * np.cos(theta)
    y_distorted = r_prime * np.sin(theta)
    
    u_distorted = fx * x_distorted + cx_val
    v_distorted = fy * y_distorted + cy_val
    return cv2.remap(img, u_distorted.astype(np.float32), v_distorted.astype(np.float32), interpolation=cv2.INTER_LINEAR)

def method_perspective_warp(img, k1, k2, k3, k4, fx_scale, fy_scale, cx, cy, k5=0, k6=0):
    """
    Method 5: Perspective Warp Approximation
    """
    h, w = img.shape[:2]
    src_pts = np.float32([[0, 0], [w-1, 0], [0, h-1], [w-1, h-1]])
    dx1 = k1 * w * 0.1
    dy1 = k1 * h * 0.1
    dx2 = k2 * w * 0.1
    dst_pts = np.float32([[0 + dx1, 0 + dy1], [w-1 - dx1, 0 + dy1], [0 - dx2, h-1 - dy1], [w-1 + dx2, h-1 - dy1]])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR)

def method_defisheye_linear(img, k1, k2, k3, k4, fx_scale, fy_scale, cx, cy, k5=0, k6=0):
    """
    Method 6: Defisheye Linear Projection (User Custom Math)
    Based on r = f * theta
    - k1 scalar scales FOV around 230 deg (approx +/- 100)
    - k2 scalar scales PFOV around 165 deg (approx +/- 100)
    """
    h, w = img.shape[:2]
    
    # Map sliders offsets into actual large angle coordinates
    fov = 230.0 + k1 * 100.0  # Slider center at 230.0
    pfov = 165.0 + k2 * 100.0 # Slider center at 165.0
    
    # Pre-calc constants
    dim = np.sqrt(w**2 + h**2) # fullframe
    fov_rad = fov * np.pi / 180.0
    pfov_rad = pfov * np.pi / 180.0
    
    ifoc = dim / fov_rad
    ofoc = dim / (2.0 * np.tan(pfov_rad / 2.0))
    
    # Grid coordinates
    grid_u, grid_v = np.meshgrid(np.arange(w), np.arange(h))
    xu = grid_u - cx
    yu = grid_v - cy
    ru = np.sqrt(xu**2 + yu**2)
    
    # Calculate Angle phi
    phi = np.arctan(ru / ofoc)
    
    # Fisheye Radius
    rr = ifoc * phi
    
    # Map back to distorted coordinates
    with np.errstate(divide='ignore', invalid='ignore'):
        fac = rr / ru
        fac[ru == 0] = 1.0
        
    xf = xu * fac + cx
    yf = yu * fac + cy
    
    return cv2.remap(img, xf.astype(np.float32), yf.astype(np.float32), 
                     interpolation=cv2.INTER_LINEAR)




def method_sphere_perspective(
    img,
    k1, k2, k3, k4,
    fx_scale, fy_scale,
    cx, cy,
    k5=0, k6=0
):

    h, w = img.shape[:2]

    print(f"k1: {k1}, k2: {k2}, k3: {k3}, k4: {k4}, k5: {k5}, k6: {k6}")
    # --------------------------------------------------
    # 1. Camera parameters
    # --------------------------------------------------
     # parameters
    fov = k1
    zoom = k2
    yaw = np.deg2rad(k3)
    pitch = np.deg2rad(k4)
    roll = np.deg2rad(k5)

    f = (w / (2 * np.tan(np.deg2rad(fov) / 2))) * zoom

    fx = f * fx_scale
    fy = f * fy_scale

    # --------------------------------------------------
    # 2. Pixel grid → camera rays
    # --------------------------------------------------
    u, v = np.meshgrid(np.arange(w), np.arange(h))

    X = (u - cx) / fx
    Y = (v - cy) / fy
    Z = np.ones_like(X)

    # normalize rays
    norm = np.sqrt(X**2 + Y**2 + Z**2)
    X /= norm
    Y /= norm
    Z /= norm

    # --------------------------------------------------
    # 3. Rotation matrices
    # --------------------------------------------------
    Ry = np.array([
        [ np.cos(yaw), 0, np.sin(yaw)],
        [ 0,            1, 0          ],
        [-np.sin(yaw), 0, np.cos(yaw)]
    ])

    Rx = np.array([
        [1, 0,              0             ],
        [0, np.cos(pitch), -np.sin(pitch)],
        [0, np.sin(pitch),  np.cos(pitch)]
    ])

    Rz = np.array([
        [np.cos(roll), -np.sin(roll), 0],
        [np.sin(roll),  np.cos(roll), 0],
        [0,             0,            1]
    ])

    R = Rz @ Rx @ Ry

    XYZ = np.stack([X, Y, Z], axis=-1)
    XYZr = XYZ @ R.T

    Xr = XYZr[..., 0]
    Yr = XYZr[..., 1]
    Zr = XYZr[..., 2]

    # --------------------------------------------------
    # 4. Perspective projection (THE KEY STEP)
    # --------------------------------------------------
    eps = 1e-8
    Zr = np.maximum(Zr, eps)  # avoid divide-by-zero

    xp = Xr / Zr
    yp = Yr / Zr

    # optional learnable radial tweak
    r2 = xp**2 + yp**2
    xp *= (1 + k6 * r2)
    yp *= (1 + k6 * r2)

    # --------------------------------------------------
    # 5. Back to pixels
    # --------------------------------------------------
    map_x = cx + fx * xp
    map_y = cy + fy * yp

    # --------------------------------------------------
    # 6. Remap
    # --------------------------------------------------
    return cv2.remap(
        img,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT
    )


def method_sphere_stereographic(
    img,
    k1, k2, k3, k4,
    fx_scale, fy_scale,
    cx, cy,
    k5=0, k6=0
):
    """
    Sphere → Stereographic projection correction

    Parameters
    ----------
    k1 : FOV control
    k2 : zoom
    k3 : yaw   (-1~1 → -pi~pi)
    k4 : pitch (-1~1 → -pi/2~pi/2)
    k5 : roll  (-1~1 → -pi~pi)
    k6 : reserved distortion
    """

    h, w = img.shape[:2]

    # --------------------------------------------------
    # 1. Camera parameters
    # --------------------------------------------------
    # parameters
    fov = k1
    zoom = k2
    yaw = np.deg2rad(k3)
    pitch = np.deg2rad(k4)
    roll = np.deg2rad(k5)

    # focal length from FOV
    f = (w / (2 * np.tan(np.deg2rad(fov) / 2))) * zoom

    fx = f * fx_scale
    fy = f * fy_scale

    # --------------------------------------------------
    # 2. Pixel grid
    # --------------------------------------------------
    u, v = np.meshgrid(np.arange(w), np.arange(h))

    X = (u - cx) / fx
    Y = (v - cy) / fy
    Z = np.ones_like(X)

    # normalize rays
    norm = np.sqrt(X**2 + Y**2 + Z**2)
    X /= norm
    Y /= norm
    Z /= norm

    # --------------------------------------------------
    # 3. Rotation matrices
    # --------------------------------------------------

    # Yaw (Y-axis)
    Ry = np.array([
        [ np.cos(yaw), 0, np.sin(yaw)],
        [ 0,            1, 0          ],
        [-np.sin(yaw), 0, np.cos(yaw)]
    ])

    # Pitch (X-axis)
    Rx = np.array([
        [1, 0,              0             ],
        [0, np.cos(pitch), -np.sin(pitch)],
        [0, np.sin(pitch),  np.cos(pitch)]
    ])

    # Roll (Z-axis)
    Rz = np.array([
        [np.cos(roll), -np.sin(roll), 0],
        [np.sin(roll),  np.cos(roll), 0],
        [0,             0,            1]
    ])

    # Combined rotation
    R = Rz @ Rx @ Ry

    # apply rotation
    XYZ = np.stack([X, Y, Z], axis=-1)
    XYZr = XYZ @ R.T

    Xr = XYZr[..., 0]
    Yr = XYZr[..., 1]
    Zr = XYZr[..., 2]

    # --------------------------------------------------
    # 4. Stereographic projection
    # --------------------------------------------------
    eps = 1e-8
    denom = (1.0 - Zr + eps)

    xs = Xr / denom
    ys = Yr / denom

    # optional radial tweak (learnable)
    r2 = xs**2 + ys**2
    xs *= (1 + k6 * r2)
    ys *= (1 + k6 * r2)

    # --------------------------------------------------
    # 5. Back to pixel coordinates
    # --------------------------------------------------
    map_x = cx + fx * xs
    map_y = cy + fy * ys

    # --------------------------------------------------
    # 6. Remap
    # --------------------------------------------------
    return cv2.remap(
        img,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT
    )

def method_sphere_cylindrical(
    img, k1, k2, k3, k4,
    fx_scale, fy_scale,
    cx, cy,
    k5=0, k6=0):

    h, w = img.shape[:2]

    # parameters
    fov = k1
    zoom = k2
    yaw = np.deg2rad(k3)
    pitch = np.deg2rad(k4)
    roll = np.deg2rad(k5)

    f = (w / (2 * np.tan(np.deg2rad(fov)/2))) * zoom

    grid_u, grid_v = np.meshgrid(np.arange(w), np.arange(h))

    # perspective rays
    X = (grid_u - cx) / f
    Y = (grid_v - cy) / f
    Z = np.ones_like(X)

    # --- YAW ---
    Xr = X*np.cos(yaw) + Z*np.sin(yaw)
    Zr = -X*np.sin(yaw) + Z*np.cos(yaw)

    # --- PITCH ---
    Yr = Y*np.cos(pitch) - Zr*np.sin(pitch)
    Zr = Y*np.sin(pitch) + Zr*np.cos(pitch)

    # --- ROLL ---
    Xrr = Xr*np.cos(roll) - Yr*np.sin(roll)
    Yrr = Xr*np.sin(roll) + Yr*np.cos(roll)

    Xr = Xrr
    Yr = Yrr

    # ===== CYLINDRICAL PROJECTION =====
    theta = np.arctan2(Xr, Zr)
    h_cyl = Yr / np.sqrt(Xr**2 + Zr**2)

    # map back to fisheye radius
    r = np.sqrt(theta**2 + h_cyl**2)

    map_x = cx + theta * w / np.pi
    map_y = cy + h_cyl * h / 2

    return cv2.remap(
        img,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT
    )