"""Eye detection module using Haar Cascades."""

import cv2
import numpy as np


class EyeDetector:
    """Detect eyes and iris regions in images."""
    
    def __init__(self, face_cascade_path, eye_cascade_path):
        """Initialize cascade classifiers.
        
        Args:
            face_cascade_path: Path to face cascade XML file
            eye_cascade_path: Path to eye cascade XML file
        """
        self.face_cascade = cv2.CascadeClassifier(face_cascade_path)
        self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
    
    def detect_faces(self, image, scale_factor=1.1, min_neighbors=5):
        """Detect faces in image.
        
        Args:
            image: Input image
            scale_factor: Scale factor for cascade classifier
            min_neighbors: Minimum neighbors for valid detection
            
        Returns:
            Array of detected face coordinates (x, y, w, h)
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=(30, 30)
        )
        return faces
    
    def detect_eyes(self, image, face_region, scale_factor=1.05, min_neighbors=3):
        """Detect eyes within face region.
        
        Args:
            image: Input image
            face_region: Face region (x, y, w, h)
            scale_factor: Scale factor for cascade classifier
            min_neighbors: Minimum neighbors for valid detection
            
        Returns:
            Array of detected eye coordinates
        """
        x, y, w, h = face_region
        face_roi = image[y:y+h, x:x+w]
        gray_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        
        eyes = self.eye_cascade.detectMultiScale(
            gray_roi,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=(15, 15)
        )
        return eyes, (x, y)
    
    def detect_iris_circle(self, image, method='hough'):
        """Detect iris circle using various methods.
        
        Args:
            image: Grayscale image of eye region
            method: Detection method ('hough' or 'contour')
            
        Returns:
            Tuple of (center_x, center_y, radius) or None
        """
        if method == 'hough':
            return self._detect_iris_hough(image)
        elif method == 'contour':
            return self._detect_iris_contour(image)
        return None
    
    def _detect_iris_hough(self, image):
        """Detect iris using Hough Circle Transform."""
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=50,
            param1=50,
            param2=30,
            minRadius=10,
            maxRadius=100
        )
        
        if circles is not None:
            circles = np.uint16(np.around(circles))
            x, y, r = circles[0][0]
            return (x, y, r)
        return None
    
    def _detect_iris_contour(self, image):
        """Detect iris using contour detection."""
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            (x, y), radius = cv2.minEnclosingCircle(largest_contour)
            return (int(x), int(y), int(radius))
        return None
