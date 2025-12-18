"""Utility functions for image processing and visualization."""

import cv2
import numpy as np
import os
from pathlib import Path


def load_image(image_path):
    """Load image from file.
    
    Args:
        image_path: Path to image file
        
    Returns:
        Image in BGR format or None if failed
    """
    if not os.path.exists(image_path):
        print(f"Error: Image file not found: {image_path}")
        return None
    
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Failed to load image: {image_path}")
        return None
    
    return image


def save_image(image, output_path, filename):
    """Save image to file.
    
    Args:
        image: Image to save
        output_path: Directory path for output
        filename: Filename for output
        
    Returns:
        Full path to saved file
    """
    Path(output_path).mkdir(parents=True, exist_ok=True)
    full_path = os.path.join(output_path, filename)
    cv2.imwrite(full_path, image)
    return full_path


def resize_image(image, width=None, height=None, inter=cv2.INTER_AREA):
    """Resize image maintaining aspect ratio.
    
    Args:
        image: Input image
        width: Target width (None to auto-calculate)
        height: Target height (None to auto-calculate)
        inter: Interpolation method
        
    Returns:
        Resized image
    """
    h, w = image.shape[:2]
    
    if width is None and height is None:
        return image
    
    if width is None:
        ratio = height / float(h)
        width = int(w * ratio)
    
    if height is None:
        ratio = width / float(w)
        height = int(h * ratio)
    
    resized = cv2.resize(image, (width, height), interpolation=inter)
    return resized


def draw_iris_detection(image, iris_center, iris_radius, color=(0, 255, 0), thickness=2):
    """Draw iris detection on image.
    
    Args:
        image: Input image
        iris_center: Tuple (x, y) of iris center
        iris_radius: Radius of iris circle
        color: BGR color tuple
        thickness: Line thickness
        
    Returns:
        Image with drawn iris circle
    """
    result = image.copy()
    if iris_center is not None and iris_radius is not None:
        cv2.circle(result, iris_center, iris_radius, color, thickness)
        cv2.circle(result, iris_center, 2, (0, 0, 255), -1)  # Mark center
    return result


def visualize_segmentation(original, masks_dict, title="Iris Color Segmentation"):
    """Visualize segmentation results.
    
    Args:
        original: Original image
        masks_dict: Dictionary of color masks
        title: Window title
    """
    # Create subplot layout
    n_masks = len(masks_dict)
    rows = (n_masks + 2) // 3
    cols = min(3, n_masks)
    
    # Display original
    cv2.imshow(title, original)
    
    # Display each mask
    for i, (color_name, mask) in enumerate(masks_dict.items()):
        cv2.imshow(f"{color_name} mask", mask)


def display_image(image, title="Image", wait_key=0):
    """Display image in window.
    
    Args:
        image: Image to display
        title: Window title
        wait_key: Wait time in milliseconds (0 = wait for key press)
    """
    cv2.imshow(title, image)
    cv2.waitKey(wait_key)


def close_all_windows():
    """Close all OpenCV windows."""
    cv2.destroyAllWindows()


def crop_region(image, x, y, width, height):
    """Crop region from image.
    
    Args:
        image: Input image
        x, y: Top-left coordinates
        width, height: Region dimensions
        
    Returns:
        Cropped region
    """
    return image[y:y+height, x:x+width]


def convert_mask_to_colored(mask, color=(0, 255, 0)):
    """Convert grayscale mask to colored image.
    
    Args:
        mask: Binary mask
        color: BGR color tuple
        
    Returns:
        Colored image
    """
    colored = np.zeros((*mask.shape, 3), dtype=np.uint8)
    colored[mask > 0] = color
    return colored


def overlay_mask(image, mask, alpha=0.5, color=(0, 255, 0)):
    """Overlay mask on image.
    
    Args:
        image: Original image
        mask: Binary mask
        alpha: Transparency (0-1)
        color: BGR color tuple
        
    Returns:
        Image with overlaid mask
    """
    colored_mask = convert_mask_to_colored(mask, color)
    result = cv2.addWeighted(image, 1-alpha, colored_mask, alpha, 0)
    return result
