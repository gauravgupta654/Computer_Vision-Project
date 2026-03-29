"""
Multi-Face Emotion Detection Demo
==================================

This script demonstrates the multi-face detection capability of the emotion detection system.

Author: AI Assistant
Date: 2026-03-29
"""

import cv2
import numpy as np
import sys
import os
from pathlib import Path

# Add src directory to path
src_path = Path(__file__).parent / "src"
sys.path.append(str(src_path))

from emotion_detector import EmotionDetector

def demo_multi_face():
    """
    Demonstrate multi-face emotion detection with enhanced visualization.
    """
    print("=" * 60)
    print("MULTI-FACE EMOTION DETECTION DEMO")
    print("=" * 60)
    print("This demo shows how the system detects multiple faces simultaneously")
    print("Each person will have their own emotion label and confidence score")
    print("\nInstructions:")
    print("- Position multiple people in front of the camera")
    print("- Each face will be detected and labeled individually")
    print("- Press 'q' to quit, 's' to save frame")
    print("=" * 60)
    
    try:
        # Initialize detector
        detector = EmotionDetector(
            model_path='models/emotion_model_best.h5',
            cascade_path='utils/haarcascade_frontalface_default.xml'
        )
        
        # Setup logging
        detector.setup_logging('logs/multi_face_demo.csv')
        
        # Initialize camera
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        # Set camera properties for wider view (better for multiple faces)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("✅ Camera initialized. Starting multi-face detection...")
        print("💡 Tip: Position 2-3 people in front of the camera for best results!")
        
        face_count_history = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect faces
            if detector.use_mediapipe:
                faces = detector.detect_faces_mediapipe(frame)
            else:
                faces = detector.detect_faces_opencv(frame)
            
            # Track face count
            current_face_count = len(faces)
            face_count_history.append(current_face_count)
            if len(face_count_history) > 30:
                face_count_history.pop(0)
            
            # Process each detected face
            for i, face_box in enumerate(faces):
                x, y, w, h = face_box
                
                # Extract face ROI
                face_roi = frame[y:y+h, x:x+w]
                
                if face_roi.size > 0:
                    # Predict emotion
                    emotion, confidence = detector.predict_emotion(face_roi)
                    
                    # Smooth emotion prediction
                    smoothed_emotion, smoothed_confidence = detector.smooth_emotion(emotion, confidence, face_box)
                    
                    # Draw emotion information with person number
                    detector.draw_emotion_info(frame, face_box, smoothed_emotion, smoothed_confidence)
                    
                    # Add person number
                    person_text = f"Person {i+1}"
                    cv2.putText(frame, person_text, (x, y-30), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.6, (255, 255, 255), 2)
                    
                    # Log emotion for each person
                    detector.log_emotion(smoothed_emotion, smoothed_confidence, face_box)
            
            # Draw multi-face statistics
            avg_faces = np.mean(face_count_history) if face_count_history else 0
            max_faces = max(face_count_history) if face_count_history else 0
            
            # Statistics panel
            stats_text = [
                f"Current Faces: {current_face_count}",
                f"Average (30 frames): {avg_faces:.1f}",
                f"Max Detected: {max_faces}",
                f"Detection Mode: {'MediaPipe' if detector.use_mediapipe else 'OpenCV'}"
            ]
            
            # Draw statistics background
            cv2.rectangle(frame, (10, 10), (350, 120), (0, 0, 0), -1)
            cv2.rectangle(frame, (10, 10), (350, 120), (0, 255, 0), 2)
            
            # Draw statistics text
            for i, text in enumerate(stats_text):
                cv2.putText(frame, text, (20, 35 + i*25), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.6, (0, 255, 0), 2)
            
            # Draw instructions
            instructions = "Multi-Face Demo | Press 'q' to quit | 's' to save frame"
            cv2.putText(frame, instructions, (10, frame.shape[0] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show frame
            cv2.imshow('Multi-Face Emotion Detection Demo', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save current frame
                timestamp = cv2.getTickCount()
                save_path = f'logs/multi_face_demo_{timestamp}.jpg'
                cv2.imwrite(save_path, frame)
                print(f"📸 Multi-face demo frame saved: {save_path}")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        print("\n✅ Multi-face demo completed!")
        print(f"📊 Statistics:")
        print(f"   - Average faces detected: {avg_faces:.1f}")
        print(f"   - Maximum faces detected: {max_faces}")
        print(f"   - Log saved to: logs/multi_face_demo.csv")
        
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    demo_multi_face()
