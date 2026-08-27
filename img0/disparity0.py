
import cv2
import numpy as np
from matplotlib import pyplot as plt

# img_left = cv2.imread('img0\im0.png', cv2.IMREAD_GRAYSCALE)
# img_right = cv2.imread('img0\im1.png', cv2.IMREAD_GRAYSCALE)

# stereo = cv2.StereoBM_create(numDisparities=270, blockSize=15)
# disparity = stereo.compute(img_left,img_right)
# plt.imshow(disparity,'gray')
# plt.show()

# cv2.namedWindow('disp', cv2.WINDOW_NORMAL)
# cv2.resizeWindow('disp', 800, 1200)

# cv2.createTrackbar('numDisparities', 'disp', 1, 50, nothing)
# cv2.createTrackbar('blockSize', 'disp', 5, 50, nothing)
# cv2.createTrackbar('preFilterType', 'disp', 1, 1, nothing)
# cv2.createTrackbar('preFilterSize', 'disp', 2, 25, nothing)
# cv2.createTrackbar('preFilterCap', 'disp', 5, 62, nothing)
# cv2.createTrackbar('textureThreshold', 'disp', 10, 100, nothing)
# cv2.createTrackbar('uniquenessRatio', 'disp', 15, 100, nothing)
# cv2.createTrackbar('speckleRange', 'disp', 0, 100, nothing)
# cv2.createTrackbar('speckleWindowSize', 'disp', 3, 25, nothing)
# cv2.createTrackbar('disp12MaxDiff', 'disp', 0, 100, nothing)
# cv2.createTrackbar('minDisparity', 'disp', 0, 25, nothing)

# stereo = cv2.StereoBM_create()

# Left_nice = cv2.imread('c:/calimages/nice_cam_left_.jpg')
# Right_nice = cv2.imread('c:/calimages/nice_cam_right_.jpg')
# Left_nice = cv2.cvtColor(Left_nice, cv2.COLOR_BGR2GRAY)
# Right_nice = cv2.cvtColor(Right_nice, cv2.COLOR_BGR2GRAY)

# while True:
#     # Updating the parameters based on the trackbar positions
#     numDisparities = cv2.getTrackbarPos('numDisparities', 'disp') * 16
#     blockSize = cv2.getTrackbarPos('blockSize', 'disp') * 2 + 5
#     preFilterType = cv2.getTrackbarPos('preFilterType', 'disp')
#     preFilterSize = cv2.getTrackbarPos('preFilterSize', 'disp') * 2 + 5
#     preFilterCap = cv2.getTrackbarPos('preFilterCap', 'disp')
#     textureThreshold = cv2.getTrackbarPos('textureThreshold', 'disp')
#     uniquenessRatio = cv2.getTrackbarPos('uniquenessRatio', 'disp')
#     speckleRange = cv2.getTrackbarPos('speckleRange', 'disp')
#     speckleWindowSize = cv2.getTrackbarPos('speckleWindowSize', 'disp') * 2
#     disp12MaxDiff = cv2.getTrackbarPos('disp12MaxDiff', 'disp')
#     minDisparity = cv2.getTrackbarPos('minDisparity', 'disp')

#     # Setting the updated parameters before computing disparity map
#     stereo.setNumDisparities(numDisparities)
#     stereo.setBlockSize(blockSize)
#     stereo.setPreFilterType(preFilterType)
#     stereo.setPreFilterSize(preFilterSize)
#     stereo.setPreFilterCap(preFilterCap)
#     stereo.setTextureThreshold(textureThreshold)
#     stereo.setUniquenessRatio(uniquenessRatio)
#     stereo.setSpeckleRange(speckleRange)
#     stereo.setSpeckleWindowSize(speckleWindowSize)
#     stereo.setDisp12MaxDiff(disp12MaxDiff)
#     stereo.setMinDisparity(minDisparity)

#     # Calculating disparity using the StereoBM algorithm
#     disparity = stereo.compute(Left_nice, Right_nice)
#     # NOTE: Code returns a 16bit signed single channel image,
#     # CV_16S containing a disparity map scaled by 16. Hence it
#     # is essential to convert it to CV_32F and scale it down 16 times.

#     # Converting to float32
#     disparity = disparity.astype(np.float32)

#     # Scaling down the disparity values and normalizing them
#     disparity = (disparity / 16.0 - minDisparity) / numDisparities

#     # Displaying the disparity map
#     cv2.imshow("disp", disparity)
#     # Close window using esc key
#     if cv2.waitKey(1) == 27:
#         break
# stereo = cv2.StereoSGBM_create(
#     minDisparity=0,
#     numDisparities=ndisp_aligned,
#     blockSize=11,  
#     P1=8 * 1 * 11 * 11,
#     P2=32 * 1 * 11 * 11,
#     disp12MaxDiff=1,
#     uniquenessRatio=15,
#     speckleWindowSize=100,
#     speckleRange=2,
#     mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
# )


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

def save_disparity_map(disparity, filename='disparity_map.png'):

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
width = 2964
height = 2000
ndisp = 270  
ndisp_aligned = 272  # It must be divisible by 16
block_size = 11       # Must be odd

doffs = 124.343
baseline = 193.001
focal_length = 3979.911  

# Read images 
img_left = cv2.imread('img0\im0.png', cv2.IMREAD_GRAYSCALE)
img_right = cv2.imread('img0\im1.png', cv2.IMREAD_GRAYSCALE)

# Force resize if they don't match your metadata dimension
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
save_disparity_map(disparity, 'disparity_map.png')

# 7. Print depth for a specific pixel (center of image)
print_pixel_depth(disparity, int(width/2), int(height/2), baseline, focal_length)

cv2.waitKey(0)
cv2.destroyAllWindows()