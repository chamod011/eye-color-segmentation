"""Camera-based real-time iris segmentation."""

import cv2
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.eye_detector import EyeDetector
from src.iris_segmentation import IrisSegmentation
from src.config import IRIS_COLOR_RANGES, FACE_CASCADE_PATH, EYE_CASCADE_PATH
from src.utils import resize_image, draw_iris_detection, overlay_mask


def main():
    """Real-time iris segmentation from camera."""
    
    # Initialize
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera")
        return
    
    eye_detector = EyeDetector(FACE_CASCADE_PATH, EYE_CASCADE_PATH)
    iris_seg = IrisSegmentation(IRIS_COLOR_RANGES)
    
    print("Starting real-time iris segmentation...")
    print("Press 'q' to exit")
    print()
    
    frame_count = 0
    process_interval = 3  # Process every Nth frame for speed
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = resize_image(frame, width=500)
        display_frame = frame.copy()
        
        frame_count += 1
        
        # Process frame
        if frame_count % process_interval == 0:
            # Detect faces
            faces = eye_detector.detect_faces(frame)
            
            for face_idx, face in enumerate(faces):
                x, y, w, h = face
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
                # Detect eyes
                eyes, face_offset = eye_detector.detect_eyes(frame, face)
                
                for eye_idx, eye in enumerate(eyes):
                    ex, ey, ew, eh = eye
                    eye_x = face_offset[0] + ex
                    eye_y = face_offset[1] + ey
                    
                    # Draw eye rectangle
                    cv2.rectangle(display_frame, (eye_x, eye_y), 
                                (eye_x+ew, eye_y+eh), (255, 0, 0), 1)
                    
                    # Extract eye region
                    eye_region = frame[eye_y:eye_y+eh, eye_x:eye_x+ew]
                    gray_eye = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
                    
                    # Detect iris
                    iris_center = eye_detector.detect_iris_circle(gray_eye)
                    
                    if iris_center:
                        # Convert to frame coordinates
                        iris_x = eye_x + iris_center[0]
                        iris_y = eye_y + iris_center[1]
                        iris_r = iris_center[2]
                        
                        # Draw iris
                        cv2.circle(display_frame, (iris_x, iris_y), iris_r, (0, 255, 0), 2)
                        cv2.circle(display_frame, (iris_x, iris_y), 2, (0, 0, 255), -1)
                        
                        # Classify color
                        iris_region = iris_seg.extract_iris_region(eye_region, iris_center, iris_r)
                        detected_color, confidence = iris_seg.classify_iris_color(iris_region)
                        
                        # Display info
                        confidence_val = confidence.get(detected_color, 0)
                        text = f"{detected_color} ({confidence_val:.0%})"
                        cv2.putText(display_frame, text, (eye_x, eye_y - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Display frame info
        cv2.putText(display_frame, f"Frame: {frame_count}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display_frame, "Press 'q' to exit", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Show frame
        cv2.imshow("Real-time Iris Segmentation", display_frame)
        
        # Check for exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Camera closed")


if __name__ == "__main__":
    main()
