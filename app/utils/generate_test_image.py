import cv2
import numpy as np

def generate_grid_image(width=800, height=800, grid_size=40):
    img = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    # 1. Draw Regular Grid Lines
    for x in range(0, width, grid_size):
        cv2.line(img, (x, 0), (x, height), (220, 220, 220), 1) # light gray grid
    for y in range(0, height, grid_size):
        cv2.line(img, (0, y), (width, y), (220, 220, 220), 1)

    center_x = width // 2
    center_y = height // 2
    
    # 2. Draw Main Center Axes in Red Thicker
    cv2.line(img, (center_x, 0), (center_x, height), (0, 0, 255), 3)
    cv2.line(img, (0, center_y), (width, center_y), (0, 0, 255), 3)

    # 3. Add Coordinate Text Labels along center axes
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.3 # smaller for layout
    thickness = 1
    color = (0, 0, 0) # Black text
    
    # Horizontal labels (X coordinates along the horizontal center axis)
    for x in range(0, width, grid_size):
        cv2.line(img, (x, 0), (x, height), (0, 0, 0), 1) # Solid grid line
        # Offset slightly from the axis to avoid intersecting lines
        cv2.putText(img, str(x), (x + 2, center_y - 4), font, font_scale, color, thickness)
        
    # Vertical labels (Y coordinates along the vertical center axis)
    for y in range(0, height, grid_size):
        cv2.line(img, (0, y), (width, y), (0, 0, 0), 1)
        cv2.putText(img, str(y), (center_x + 4, y - 4), font, font_scale, color, thickness)

    # Mark the precise center coordinates text value
    cv2.putText(img, f"({center_x},{center_y})", (center_x + 6, center_y + 16), font, 0.4, (255, 0, 0), 1)

    return img

def distort_image_barrel(img, k1=-0.5, k2=0.1):
    h, w = img.shape[:2]
    fx = w / 2.0
    fy = h / 2.0
    cx = w / 2.0
    cy = h / 2.0
    
    grid_u, grid_v = np.meshgrid(np.arange(w), np.arange(h))
    x = (grid_u - cx) / fx
    y = (grid_v - cy) / fy
    r2 = x*x + y*y
    
    # Forward-like Distortion approximation map
    factor = 1.0 + k1 * r2 + k2 * (r2**2)
    
    x_distorted = x * factor
    y_distorted = y * factor
    
    u_distorted = fx * x_distorted + cx
    v_distorted = fy * y_distorted + cy
    
    return cv2.remap(img, u_distorted.astype(np.float32), v_distorted.astype(np.float32), 
                     interpolation=cv2.INTER_LINEAR)

def main():
    grid = generate_grid_image()
    distorted = distort_image_barrel(grid, k1=0.4, k2=0.1) # Add pincushion/barrel effect
    cv2.imwrite("test_grid_sq.png", grid)
    cv2.imwrite("test_distorted_sq.png", distorted)
    print("Generated test_grid_sq.png and test_distorted_sq.png")

if __name__ == "__main__":
    main()
