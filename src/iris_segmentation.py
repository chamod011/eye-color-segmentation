"""Iris color segmentation module."""

import cv2
import numpy as np
from collections import defaultdict


class IrisSegmentation:
    """Segment iris colors from eye images."""
    
    def __init__(self, color_ranges):
        """Initialize with iris color ranges.
        
        Args:
            color_ranges: Dictionary of color ranges in HSV
        """
        self.color_ranges = color_ranges
    
    def segment_iris(self, image):
        """Segment iris region from eye image.
        
        Args:
            image: Input eye image (BGR)
            
        Returns:
            Dictionary containing masks and detected colors
        """
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Create masks for each iris color
        masks = {}
        for color_name, ranges in self.color_ranges.items():
            mask = self._create_color_mask(hsv, ranges)
            masks[color_name] = mask
        
        return masks
    
    def _create_color_mask(self, hsv_image, color_range):
        """Create binary mask for specific color range.
        
        Args:
            hsv_image: Image in HSV color space
            color_range: Dictionary with lower, saturation, value ranges
            
        Returns:
            Binary mask
        """
        lower_h, upper_h = color_range['lower']
        lower_s, upper_s = color_range['saturation']
        lower_v, upper_v = color_range['value']
        
        # Handle hue wraparound (red spans 0-10 and 170-180)
        if lower_h > upper_h:
            lower = np.array([lower_h, lower_s, lower_v])
            upper = np.array([180, upper_s, upper_v])
            mask1 = cv2.inRange(hsv_image, lower, upper)
            
            lower = np.array([0, lower_s, lower_v])
            upper = np.array([upper_h, upper_s, upper_v])
            mask2 = cv2.inRange(hsv_image, lower, upper)
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            lower = np.array([lower_h, lower_s, lower_v])
            upper = np.array([upper_h, upper_s, upper_v])
            mask = cv2.inRange(hsv_image, lower, upper)
        
        return mask
    
    def classify_iris_color(self, image):
        """Classify the dominant iris color.
        
        Args:
            image: Input eye image (BGR)
            
        Returns:
            Tuple of (detected_color, confidence_scores)
        """
        masks = self.segment_iris(image)
        
        # Count pixels for each color
        pixel_counts = {}
        total_pixels = 0
        
        for color_name, mask in masks.items():
            pixel_count = cv2.countNonZero(mask)
            pixel_counts[color_name] = pixel_count
            total_pixels += pixel_count
        
        if total_pixels == 0:
            return 'unknown', {}
        
        # Calculate confidence scores
        confidence_scores = {
            color: count / total_pixels for color, count in pixel_counts.items()
        }
        
        # Get dominant color
        dominant_color = max(confidence_scores, key=confidence_scores.get)
        
        return dominant_color, confidence_scores
    
    def get_iris_mask(self, image, iris_center, iris_radius):
        """Extract iris region as mask.
        
        Args:
            image: Input image
            iris_center: Tuple (x, y) of iris center
            iris_radius: Radius of iris circle
            
        Returns:
            Binary mask of iris region
        """
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.circle(mask, iris_center, iris_radius, 255, -1)
        return mask
    
    def extract_iris_region(self, image, iris_center, iris_radius):
        """Extract iris region from image.
        
        Args:
            image: Input image
            iris_center: Tuple (x, y) of iris center
            iris_radius: Radius of iris circle
            
        Returns:
            Extracted iris region image
        """
        mask = self.get_iris_mask(image, iris_center, iris_radius)
        iris_region = cv2.bitwise_and(image, image, mask=mask)
        return iris_region
    
    def refine_mask(self, mask, kernel_size=5):
        """Refine segmentation mask using morphological operations.
        
        Args:
            mask: Input binary mask
            kernel_size: Size of morphological kernel
            
        Returns:
            Refined mask
        """
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        
        # Apply morphological operations
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)  # Remove noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # Fill holes
        
        return mask
