"""Configuration settings for iris color segmentation."""

import cv2

# Color ranges for different iris colors (in HSV)
# Format: (hue_min, hue_max, sat_min, sat_max, val_min, val_max)
IRIS_COLOR_RANGES = {
    'brown': {
        'lower': (0, 25),      # Hue range
        'saturation': (30, 255),
        'value': (40, 255)
    },
    'blue': {
        'lower': (100, 130),   # Hue range
        'saturation': (30, 255),
        'value': (40, 255)
    },
    'green': {
        'lower': (50, 90),     # Hue range
        'saturation': (30, 255),
        'value': (40, 255)
    },
    'hazel': {
        'lower': (20, 50),     # Hue range
        'saturation': (30, 255),
        'value': (40, 255)
    },
    'gray': {
        'lower': (0, 180),     # All hues
        'saturation': (0, 50),
        'value': (50, 200)
    }
}

# Face and eye cascade classifiers
FACE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
EYE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_eye.xml'

# Image processing parameters
IMAGE_SIZE = (400, 300)
GAUSSIAN_BLUR_KERNEL = (5, 5)
MORPHOLOGY_KERNEL_SIZE = (5, 5)
CANNY_THRESHOLD_LOW = 50
CANNY_THRESHOLD_HIGH = 150
HOUGH_CIRCLE_PARAM1 = 50
HOUGH_CIRCLE_PARAM2 = 30
HOUGH_CIRCLE_MIN_RADIUS = 10
HOUGH_CIRCLE_MAX_RADIUS = 100

# Paths
DATA_INPUT_PATH = './data/input/'
DATA_OUTPUT_PATH = './output/'
MODEL_PATH = './models/'
