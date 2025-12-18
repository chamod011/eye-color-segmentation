"""Example script demonstrating iris segmentation on a sample image."""

import cv2
import numpy as np
import os
from src.eye_detector import EyeDetector
from src.iris_segmentation import IrisSegmentation
from src.config import IRIS_COLOR_RANGES, FACE_CASCADE_PATH, EYE_CASCADE_PATH
from src.utils import resize_image, draw_iris_detection, display_image, close_all_windows


def create_sample_eye_image():
    """Create a sample eye image for demonstration."""
    # Create blank image (simulating eye area)
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    
    # Draw iris (blue-ish circle)
    cv2.circle(img, (50, 50), 25, (200, 150, 100), -1)  # Iris
    cv2.circle(img, (50, 50), 15, (50, 50, 50), -1)     # Pupil
    cv2.circle(img, (43, 43), 5, (255, 255, 255), -1)   # Highlight
    
    # Draw eye white
    cv2.circle(img, (50, 50), 30, (200, 200, 200), 2)
    
    # Add some texture
    noise = np.random.randint(0, 20, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    
    return img


def example_basic_segmentation():
    """Example 1: Basic iris segmentation on sample image."""
    print("=" * 60)
    print("Example 1: Basic Iris Segmentation")
    print("=" * 60)
    
    # Create or load image
    eye_image = create_sample_eye_image()
    
    # Initialize segmentation
    iris_seg = IrisSegmentation(IRIS_COLOR_RANGES)
    
    # Segment iris
    print("Segmenting iris colors...")
    masks = iris_seg.segment_iris(eye_image)
    
    # Classify
    detected_color, confidence = iris_seg.classify_iris_color(eye_image)
    print(f"\nDetected Color: {detected_color}")
    print("\nConfidence Scores:")
    for color, score in confidence.items():
        print(f"  {color:10s}: {score:6.2%}")
    
    # Display results
    display_image(eye_image, "Original Eye")
    for color_name, mask in masks.items():
        display_image(mask, f"{color_name.capitalize()} Mask")
    
    close_all_windows()


def example_iris_detection():
    """Example 2: Iris circle detection."""
    print("\n" + "=" * 60)
    print("Example 2: Iris Circle Detection")
    print("=" * 60)
    
    # Load sample image
    eye_image = create_sample_eye_image()
    gray_eye = cv2.cvtColor(eye_image, cv2.COLOR_BGR2GRAY)
    
    # Initialize detector
    detector = EyeDetector(FACE_CASCADE_PATH, EYE_CASCADE_PATH)
    
    # Detect iris
    print("Detecting iris circle...")
    iris_center = detector.detect_iris_circle(gray_eye, method='hough')
    
    if iris_center:
        print(f"Iris Center: {iris_center[0]}, {iris_center[1]}")
        print(f"Iris Radius: {iris_center[2]}")
        
        # Draw detection
        result = draw_iris_detection(eye_image, iris_center, iris_center[2], (0, 255, 0), 2)
        display_image(result, "Iris Detection")
        close_all_windows()
    else:
        print("Could not detect iris circle")


def example_iris_extraction():
    """Example 3: Extract and analyze iris region."""
    print("\n" + "=" * 60)
    print("Example 3: Iris Region Extraction")
    print("=" * 60)
    
    # Load sample image
    eye_image = create_sample_eye_image()
    gray_eye = cv2.cvtColor(eye_image, cv2.COLOR_BGR2GRAY)
    
    # Detect and extract iris
    detector = EyeDetector(FACE_CASCADE_PATH, EYE_CASCADE_PATH)
    iris_center = detector.detect_iris_circle(gray_eye, method='hough')
    
    if iris_center:
        iris_seg = IrisSegmentation(IRIS_COLOR_RANGES)
        iris_region = iris_seg.extract_iris_region(eye_image, iris_center, iris_center[2])
        
        print(f"Iris Region Shape: {iris_region.shape}")
        print(f"Iris Region Size: {iris_region.size} pixels")
        
        # Classify iris color in extracted region
        detected_color, confidence = iris_seg.classify_iris_color(iris_region)
        print(f"\nDetected Iris Color: {detected_color}")
        print("Confidence:")
        for color, score in confidence.items():
            print(f"  {color:10s}: {score:6.2%}")
        
        display_image(iris_region, "Extracted Iris")
        close_all_windows()


def example_color_range_visualization():
    """Example 4: Visualize different color ranges."""
    print("\n" + "=" * 60)
    print("Example 4: Color Range Visualization")
    print("=" * 60)
    
    # Create test image with gradient
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    for i in range(200):
        for j in range(200):
            img[i, j] = [int(255 * i/200), int(255 * j/200), 128]
    
    iris_seg = IrisSegmentation(IRIS_COLOR_RANGES)
    
    print("Creating color masks for different iris colors...")
    masks = iris_seg.segment_iris(img)
    
    # Show all masks
    print("\nColor masks generated:")
    for color_name in masks.keys():
        print(f"  - {color_name}")
        display_image(masks[color_name], f"{color_name.capitalize()} Color Range")
    
    close_all_windows()


def main():
    """Run all examples."""
    print("\n")
    print("=" * 60)
    print("IRIS COLOR SEGMENTATION EXAMPLES".center(60))
    print("=" * 60)
    print()
    
    # Run examples
    example_basic_segmentation()
    example_iris_detection()
    example_iris_extraction()
    example_color_range_visualization()
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Place your eye images in ./data/input/")
    print("2. Run: python main.py")
    print("3. Check ./output/ for results")
    print()


if __name__ == "__main__":
    main()
