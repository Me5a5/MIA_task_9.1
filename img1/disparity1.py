
import cv2
import numpy as np
from matplotlib import pyplot as plt


# ========================================

def compute_disparity(left_img, right_img, num_disparities, block_size):
   
    if num_disparities % 16 != 0:
        raise ValueError("num_disparities must be divisible by 16")
    if block_size % 2 == 0:
        raise ValueError("blockSize must be odd")
    
    stereo = cv2.StereoBM_create(num_disparities, block_size)
    disparity = stereo.compute(left_img, right_img)
    disparity = disparity.astype(np.float32) / 16.0
    return disparity
#-----------------------------------------------

def disparity_to_depth(disparity_value, baseline, focal_length):
    
    # Convert a single disparity value to depth.
    #     disparity_value: Disparity in pixels
    #     baseline: Camera baseline in mm
    #     focal_length: Focal length in pixels
    
    # Returns:
    #     depth: Depth in mm
  
    if disparity_value <= 0:
        return float('inf')
    return (baseline * focal_length) / disparity_value
#----------------------------------------------------------------

def visualize_disparity(disparity):
    # Visualize disparity map as grayscale.
    #     disparity: Float32 disparity map
    
    # Returns:
    #     Grayscale disparity image (uint8)
 
    disp_norm = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
    return np.uint8(disp_norm)
#---------------------------------------------------------------

def save_disparity_map(disparity, filename='disparity_map2.png'):

    # Save disparity map to file as grayscale.
    #     disparity: Float32 disparity map
    #     filename: Output filename

    disp_visual = visualize_disparity(disparity)
    cv2.imwrite(filename, disp_visual)
    print(f"Disparity map saved as: {filename}")
    #-------------------------------------------------------------

def print_pixel_depth(disparity, x, y, baseline, focal_length):
 
    # Print depth information for a specific pixel.
    #     disparity: Float32 disparity map
    #     x: Pixel x-coordinate
    #     y: Pixel y-coordinate
    #     baseline: Camera baseline in mm
    #     focal_length: Focal length in pixels
    
    # Returns:
    #     depth: Depth in mm

    disparity_value = disparity[y, x]
    depth = disparity_to_depth(disparity_value, baseline, focal_length)
    
    print(f"=== Depth Estimation Results ===")
    print(f"Pixel coordinate: ({x}, {y})")
    print(f"Disparity value at this pixel: {disparity_value:.2f} pixels")
    
    if depth == float('inf'):
        print(f"Estimated depth: Invalid (disparity <= 0)")
    else:
        print(f"Estimated depth: {depth:.2f} mm ({depth/1000:.3f} meters)")
    
    return depth

# ========================================

# 1. Input Data
width=2796
height=1984
ndisp=390 
ndisp_aligned = 400 # It must be divisible by 16
block_size = 11       # Must be odd

doffs = 479.489
baseline = 171.548
focal_length = 6338.47 

# Read images 
img_left = cv2.imread('img1\im0.png', cv2.IMREAD_GRAYSCALE)
img_right = cv2.imread('img1\im1.png', cv2.IMREAD_GRAYSCALE)

# Force resize if they don't match your metadata dimensions
img_left = cv2.resize(img_left, (width, height))
img_right = cv2.resize(img_right, (width, height))

# 2. Compute Disparity
disparity = compute_disparity(img_left, img_right, ndisp_aligned, block_size)

# 4. Convert Disparity to True Depth (Z = (B * f) / d)
depth_map = np.zeros_like(disparity)
valid_mask = disparity > 0
depth_map[valid_mask] = (baseline * focal_length) / disparity[valid_mask]

# 5. Display Results
disp_vis = visualize_disparity(disparity)
cv2.imshow('Disparity', disp_vis)

# 6. Save the disparity map
save_disparity_map(disparity, 'disparity_map2.png')

# 7. Print depth for a specific pixel (center of image)
print_pixel_depth(disparity, int(width/2), int(height/2), baseline, focal_length)

cv2.waitKey(0)
cv2.destroyAllWindows()