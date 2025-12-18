"""Main iris segmentation pipeline."""

import cv2
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.eye_detector import EyeDetector
from src.iris_segmentation import IrisSegmentation
from src.config import IRIS_COLOR_RANGES, FACE_CASCADE_PATH, EYE_CASCADE_PATH
from src.utils import (
    load_image, save_image, resize_image, draw_iris_detection,
    overlay_mask, display_image, close_all_windows
)


class IrisColorSegmentationPipeline:
    """Complete pipeline for iris color segmentation."""
    
    def __init__(self, output_dir='./output/'):
        """Initialize pipeline.
        
        Args:
            output_dir: Directory for output files
        """
        self.eye_detector = EyeDetector(FACE_CASCADE_PATH, EYE_CASCADE_PATH)
        self.iris_segmentation = IrisSegmentation(IRIS_COLOR_RANGES)
        self.output_dir = output_dir
    
    def process_image(self, image_path, visualize=True, save_results=True):
        """Process single image for iris segmentation.
        
        Args:
            image_path: Path to input image
            visualize: Show results in windows
            save_results: Save results to files
            
        Returns:
            Dictionary with results
        """
        # Load image
        image = load_image(image_path)
        if image is None:
            return None
        
        # Resize for processing
        image = resize_image(image, width=400)
        
        print(f"Processing: {image_path}")
        
        # Detect faces
        faces = self.eye_detector.detect_faces(image)
        if len(faces) == 0:
            print("  No faces detected")
            return None
        
        print(f"  Found {len(faces)} face(s)")
        
        results = []
        
        # Process each face
        for face_idx, face in enumerate(faces):
            x, y, w, h = face
            print(f"  Processing face {face_idx + 1}...")
            
            # Detect eyes in face
            eyes, face_offset = self.eye_detector.detect_eyes(image, face)
            if len(eyes) == 0:
                print(f"    No eyes detected in face {face_idx + 1}")
                continue
            
            print(f"    Found {len(eyes)} eye(s)")
            
            # Process each eye
            for eye_idx, eye in enumerate(eyes):
                ex, ey, ew, eh = eye
                eye_x = face_offset[0] + ex
                eye_y = face_offset[1] + ey
                
                # Extract eye region
                eye_region = image[eye_y:eye_y+eh, eye_x:eye_x+ew]
                gray_eye = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
                
                # Detect iris
                iris_center = self.eye_detector.detect_iris_circle(gray_eye)
                
                if iris_center is None:
                    print(f"      Eye {eye_idx + 1}: Iris not detected")
                    continue
                
                # Extract iris region
                iris_x, iris_y, iris_r = iris_center
                iris_region = self.iris_segmentation.extract_iris_region(
                    eye_region, (iris_x, iris_y), iris_r
                )
                
                # Segment iris colors
                iris_color, confidence = self.iris_segmentation.classify_iris_color(iris_region)
                print(f"      Eye {eye_idx + 1}: Detected color = {iris_color}")
                print(f"        Confidence: {confidence}")
                
                # Get masks
                masks = self.iris_segmentation.segment_iris(iris_region)
                
                # Refine masks
                refined_masks = {}
                for color_name, mask in masks.items():
                    refined_masks[color_name] = self.iris_segmentation.refine_mask(mask)
                
                result = {
                    'face_idx': face_idx,
                    'eye_idx': eye_idx,
                    'eye_region': eye_region,
                    'iris_region': iris_region,
                    'iris_center': (iris_x, iris_y),
                    'iris_radius': iris_r,
                    'detected_color': iris_color,
                    'confidence_scores': confidence,
                    'color_masks': refined_masks
                }
                results.append(result)
                
                # Visualize
                if visualize:
                    self._visualize_result(eye_region, iris_center, iris_color, confidence)
                
                # Save results
                if save_results:
                    self._save_result(result, image_path, face_idx, eye_idx)
        
        return results
    
    def _visualize_result(self, eye_region, iris_center, detected_color, confidence):
        """Visualize detection result.
        
        Args:
            eye_region: Eye region image
            iris_center: Iris center coordinates
            detected_color: Detected iris color
            confidence: Confidence scores
        """
        # Draw iris circle
        visualization = draw_iris_detection(eye_region, iris_center, iris_center[2])
        
        # Add text
        text = f"Color: {detected_color}"
        cv2.putText(visualization, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                   0.7, (0, 255, 0), 2)
        
        confidence_text = f"Conf: {confidence.get(detected_color, 0):.2%}"
        cv2.putText(visualization, confidence_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                   0.7, (0, 255, 0), 2)
        
        display_image(visualization, f"Detected: {detected_color}")
    
    def _save_result(self, result, image_path, face_idx, eye_idx):
        """Save result files.
        
        Args:
            result: Result dictionary
            image_path: Original image path
            face_idx: Face index
            eye_idx: Eye index
        """
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        prefix = f"{base_name}_f{face_idx}_e{eye_idx}"
        
        # Save eye region
        save_image(result['eye_region'], self.output_dir, f"{prefix}_eye.jpg")
        
        # Save iris region
        save_image(result['iris_region'], self.output_dir, f"{prefix}_iris.jpg")
        
        # Save detected visualization
        vis = draw_iris_detection(result['eye_region'], result['iris_center'],
                                 result['iris_radius'], (0, 255, 0), 2)
        save_image(vis, self.output_dir, f"{prefix}_detected.jpg")
        
        # Save color masks
        for color_name, mask in result['color_masks'].items():
            save_image(mask, self.output_dir, f"{prefix}_mask_{color_name}.jpg")
    
    def process_video(self, video_path, visualize=True, save_results=True, frame_interval=5):
        """Process video for iris segmentation.
        
        Args:
            video_path: Path to video file
            visualize: Show results in windows
            save_results: Save results to files
            frame_interval: Process every Nth frame
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Cannot open video: {video_path}")
            return
        
        frame_count = 0
        processed_frames = 0
        
        print(f"Processing video: {video_path}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_interval == 0:
                # Process frame
                frame = resize_image(frame, width=400)
                
                # Detect faces and eyes
                faces = self.eye_detector.detect_faces(frame)
                for face_idx, face in enumerate(faces):
                    x, y, w, h = face
                    eyes, face_offset = self.eye_detector.detect_eyes(frame, face)
                    
                    for eye_idx, eye in enumerate(eyes):
                        ex, ey, ew, eh = eye
                        eye_x = face_offset[0] + ex
                        eye_y = face_offset[1] + ey
                        
                        eye_region = frame[eye_y:eye_y+eh, eye_x:eye_x+ew]
                        gray_eye = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
                        
                        iris_center = self.eye_detector.detect_iris_circle(gray_eye)
                        if iris_center:
                            iris_region = self.iris_segmentation.extract_iris_region(
                                eye_region, iris_center, iris_center[2]
                            )
                            iris_color, _ = self.iris_segmentation.classify_iris_color(iris_region)
                            print(f"Frame {frame_count}: Detected {iris_color}")
                
                processed_frames += 1
            
            frame_count += 1
        
        cap.release()
        print(f"Processed {processed_frames} frames from video")


if __name__ == "__main__":
    # Example usage
    pipeline = IrisColorSegmentationPipeline(output_dir='./output/')
    
    # Process image
    image_path = './data/input/eye_image.jpg'
    if os.path.exists(image_path):
        results = pipeline.process_image(image_path, visualize=True, save_results=True)
    else:
        print(f"Please add an eye image to: {image_path}")
    
    # Keep windows open
    cv2.waitKey(0)
    cv2.destroyAllWindows()
