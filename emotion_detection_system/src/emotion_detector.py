"""
Real-time Emotion Detection System
===================================

This script performs real-time facial emotion detection using webcam feed.
It uses OpenCV for face detection and a trained CNN model for emotion classification.

Author: AI Assistant
Date: 2026-03-29
"""

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import os
import sys
from datetime import datetime
import csv
import argparse
from collections import deque

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class EmotionDetector:
    """
    A class for real-time emotion detection from webcam feed.
    """
    
    def __init__(self, model_path='../models/emotion_model_best.h5', 
                 cascade_path='../utils/haarcascade_frontalface_default.xml',
                 use_mediapipe=False):
        """
        Initialize the EmotionDetector.
        
        Args:
            model_path (str): Path to the trained emotion model
            cascade_path (str): Path to Haar Cascade XML file
            use_mediapipe (bool): Whether to use MediaPipe for face detection
        """
        self.model_path = model_path
        self.cascade_path = cascade_path
        self.use_mediapipe = use_mediapipe if use_mediapipe is not False else True # Default to True for better multi-face
        
        # Emotion labels
        self.emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        self.emotion_colors = {
            'Angry': (0, 0, 255),      # Red
            'Disgust': (0, 128, 128),   # Teal
            'Fear': (128, 0, 128),      # Purple
            'Happy': (0, 255, 0),       # Green
            'Sad': (255, 0, 0),         # Blue
            'Surprise': (0, 255, 255),  # Yellow
            'Neutral': (128, 128, 128)  # Gray
        }
        
        # Initialize face detector
        self.face_detector = None
        self.mp_face_detection = None
        self.mp_drawing = None
        
        # Load models
        self.load_models()
        
        # Face tracking for independent smoothing
        self.face_histories = [] # list of (center_x, center_y, deque)
        
        # Logging
        self.log_file = None
        self.log_writer = None
        
    def load_models(self):
        """
        Load the emotion classification model and face detection models.
        """
        print("Loading models...")
        
        # Load emotion classification model
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        self.emotion_model = load_model(self.model_path)
        print(f"Emotion model loaded from: {self.model_path}")
        
        # Load face detection model
        if self.use_mediapipe:
            try:
                import mediapipe as mp
                self.mp_face_detection = mp.solutions.face_detection
                self.mp_drawing = mp.solutions.drawing_utils
                self.face_detector = self.mp_face_detection.FaceDetection(
                    model_selection=0, min_detection_confidence=0.5
                )
                print("MediaPipe face detector loaded")
            except (ImportError, AttributeError) as e:
                print(f"MediaPipe not available ({e}), falling back to OpenCV Haar Cascade")
                self.use_mediapipe = False
        
        if not self.use_mediapipe:
            if not os.path.exists(self.cascade_path):
                # Try to find the cascade file in OpenCV installation
                cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                if os.path.exists(cascade_path):
                    self.cascade_path = cascade_path
                else:
                    raise FileNotFoundError(f"Haar Cascade file not found: {self.cascade_path}")
            
            self.face_detector = cv2.CascadeClassifier(self.cascade_path)
            print(f"OpenCV Haar Cascade loaded from: {self.cascade_path}")
    
    def setup_logging(self, log_file_path=None):
        """
        Setup emotion logging to CSV file.
        
        Args:
            log_file_path (str): Path to log file. If None, creates timestamped file.
        """
        if log_file_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file_path = f'../logs/emotion_log_{timestamp}.csv'
        
        self.log_file = log_file_path
        
        # Create logs directory if it doesn't exist
        os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
        
        # Setup CSV writer
        file_exists = os.path.isfile(log_file_path)
        self.log_writer = csv.writer(open(log_file_path, 'a', newline=''))
        
        if not file_exists:
            self.log_writer.writerow(['Timestamp', 'Emotion', 'Confidence', 'Face_X', 'Face_Y', 'Face_Width', 'Face_Height'])
        
        print(f"Logging emotions to: {log_file_path}")
    
    def preprocess_face(self, face_img):
        """
        Preprocess face image for emotion prediction.
        
        Args:
            face_img (numpy.ndarray): Face image
            
        Returns:
            numpy.ndarray: Preprocessed face image
        """
        # Convert to grayscale if needed
        if len(face_img.shape) == 3:
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        
        # Resize to 48x48 (model input size)
        face_img = cv2.resize(face_img, (48, 48))
        
        # Normalize pixel values
        face_img = face_img.astype('float32') / 255.0
        
        # Add batch and channel dimensions
        face_img = np.expand_dims(face_img, axis=0)
        face_img = np.expand_dims(face_img, axis=-1)
        
        return face_img
    
    def predict_emotion(self, face_img):
        """
        Predict emotion from face image.
        
        Args:
            face_img (numpy.ndarray): Face image
            
        Returns:
            tuple: (emotion_label, confidence_score)
        """
        # Preprocess face
        processed_face = self.preprocess_face(face_img)
        
        # Make prediction
        predictions = self.emotion_model.predict(processed_face, verbose=0)
        
        # Get the predicted emotion and confidence
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        emotion = self.emotion_labels[predicted_class]
        
        return emotion, confidence
    
    def smooth_emotion(self, emotion, confidence, face_box=None):
        """
        Smooth emotion predictions using history.
        
        Args:
            emotion (str): Current emotion prediction
            confidence (float): Current confidence score
            face_box (tuple, optional): Face bounding box (x, y, w, h)
            
        Returns:
            tuple: (smoothed_emotion, smoothed_confidence)
        """
        if face_box is None:
            return emotion, confidence
            
        x, y, w, h = face_box
        cx, cy = x + w/2, y + h/2
        
        # Find closest existing history
        best_idx = -1
        min_dist = float('inf')
        for i, (hcx, hcy, hist) in enumerate(self.face_histories):
            dist = (cx - hcx)**2 + (cy - hcy)**2
            if dist < (w/2)**2 and dist < min_dist:
                min_dist = dist
                best_idx = i
                
        if best_idx >= 0:
            hcx, hcy, hist = self.face_histories[best_idx]
            hist.append((emotion, confidence))
            self.face_histories[best_idx] = (cx, cy, hist)
            history = hist
        else:
            hist = deque(maxlen=7)
            hist.append((emotion, confidence))
            self.face_histories.append((cx, cy, hist))
            history = hist
            
        # Clean up old unused histories to prevent memory leak
        if len(self.face_histories) > 20:
            self.face_histories = self.face_histories[-10:]

        if len(history) < 3:
            return emotion, confidence
        
        # Get most common emotion in history
        emotions = [e[0] for e in history]
        emotion_counts = {e: emotions.count(e) for e in set(emotions)}
        most_common_emotion = max(emotion_counts, key=emotion_counts.get)
        
        # Average confidence for the most common emotion
        confidences = [e[1] for e in history if e[0] == most_common_emotion]
        avg_confidence = np.mean(confidences)
        
        return most_common_emotion, avg_confidence
    
    def detect_faces_opencv(self, frame):
        """
        Detect faces using OpenCV Haar Cascade.
        
        Args:
            frame (numpy.ndarray): Input frame
            
        Returns:
            list: List of face bounding boxes [(x, y, w, h), ...]
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        return faces
    
    def detect_faces_mediapipe(self, frame):
        """
        Detect faces using MediaPipe.
        
        Args:
            frame (numpy.ndarray): Input frame
            
        Returns:
            list: List of face bounding boxes [(x, y, w, h), ...]
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_detector.process(rgb_frame)
        
        faces = []
        if results.detections:
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                ih, iw, _ = frame.shape
                
                # Apply padding to match FER2013 better (FER includes some forehead/chin)
                pad_h = bboxC.height * 0.2
                pad_w = bboxC.width * 0.1
                
                x = int((bboxC.xmin - pad_w) * iw)
                y = int((bboxC.ymin - pad_h) * ih)
                w = int((bboxC.width + pad_w * 2) * iw)
                h = int((bboxC.height + pad_h * 1.5) * ih)
                
                # Ensure coordinates are within image boundaries
                x = max(0, x)
                y = max(0, y)
                w = min(iw - x, w)
                h = min(ih - y, h)
                
                if w > 0 and h > 0:
                    faces.append((x, y, w, h))
        
        return faces
    
    def draw_emotion_info(self, frame, face_box, emotion, confidence):
        """
        Draw emotion information on the frame.
        
        Args:
            frame (numpy.ndarray): Input frame
            face_box (tuple): Face bounding box (x, y, w, h)
            emotion (str): Predicted emotion
            confidence (float): Confidence score
        """
        x, y, w, h = face_box
        
        # Get emotion color
        color = self.emotion_colors.get(emotion, (0, 255, 0))
        
        # Draw bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        
        # Prepare text
        emotion_text = f"{emotion}: {confidence:.2f}"
        
        # Calculate text size
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        thickness = 2
        (text_width, text_height), baseline = cv2.getTextSize(
            emotion_text, font, font_scale, thickness
        )
        
        # Draw text background
        text_x = x
        text_y = y - 10
        cv2.rectangle(
            frame,
            (text_x, text_y - text_height - baseline),
            (text_x + text_width, text_y + baseline),
            color,
            -1
        )
        
        # Draw text
        cv2.putText(
            frame,
            emotion_text,
            (text_x, text_y),
            font,
            font_scale,
            (255, 255, 255),
            thickness
        )
        
        # Draw confidence bar
        bar_width = int(w * confidence)
        bar_height = 5
        bar_y = y + h + 10
        cv2.rectangle(frame, (x, bar_y), (x + w, bar_y + bar_height), (128, 128, 128), -1)
        cv2.rectangle(frame, (x, bar_y), (x + bar_width, bar_y + bar_height), color, -1)
    
    def log_emotion(self, emotion, confidence, face_box):
        """
        Log emotion detection to CSV file.
        
        Args:
            emotion (str): Predicted emotion
            confidence (float): Confidence score
            face_box (tuple): Face bounding box (x, y, w, h)
        """
        if self.log_writer:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            x, y, w, h = face_box
            self.log_writer.writerow([timestamp, emotion, f"{confidence:.4f}", x, y, w, h])
    
    def run(self, camera_index=0, window_name="Emotion Detection", 
            show_fps=True, save_video=False, video_path=None):
        """
        Run the real-time emotion detection.
        
        Args:
            camera_index (int): Camera index (default: 0)
            window_name (str): Window name for display
            show_fps (bool): Whether to show FPS counter
            save_video (bool): Whether to save video output
            video_path (str): Path to save video file
        """
        print("Starting emotion detection...")
        print("Press 'q' to quit, 's' to save current frame")
        
        # Initialize video capture
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera with index {camera_index}")
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Video writer
        video_writer = None
        if save_video:
            if video_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                video_path = f'../logs/emotion_detection_{timestamp}.avi'
            
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            video_writer = cv2.VideoWriter(video_path, fourcc, fps, (frame_width, frame_height))
            print(f"Saving video to: {video_path}")
        
        # FPS calculation
        fps_counter = 0
        fps_start_time = cv2.getTickCount()
        current_fps = 0
        
        try:
            while True:
                # Read frame
                ret, frame = cap.read()
                if not ret:
                    print("Failed to grab frame")
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Detect faces
                if self.use_mediapipe:
                    faces = self.detect_faces_mediapipe(frame)
                else:
                    faces = self.detect_faces_opencv(frame)
                
                # Process each detected face
                for face_box in faces:
                    x, y, w, h = face_box
                    
                    # Extract face ROI
                    face_roi = frame[y:y+h, x:x+w]
                    
                    if face_roi.size > 0:
                        # Predict emotion
                        emotion, confidence = self.predict_emotion(face_roi)
                        
                        # Smooth emotion prediction
                        smoothed_emotion, smoothed_confidence = self.smooth_emotion(emotion, confidence, face_box)
                        
                        # Draw emotion information
                        self.draw_emotion_info(frame, face_box, smoothed_emotion, smoothed_confidence)
                        
                        # Log emotion
                        self.log_emotion(smoothed_emotion, smoothed_confidence, face_box)
                
                # Calculate FPS
                if show_fps:
                    fps_counter += 1
                    if fps_counter >= 10:
                        fps_end_time = cv2.getTickCount()
                        fps_time = (fps_end_time - fps_start_time) / cv2.getTickFrequency()
                        current_fps = fps_counter / fps_time
                        fps_counter = 0
                        fps_start_time = cv2.getTickCount()
                    
                    # Draw FPS
                    fps_text = f"FPS: {current_fps:.1f}"
                    cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                               1, (0, 255, 0), 2)
                
                # Draw instructions
                instructions = "Press 'q' to quit | 's' to save frame"
                cv2.putText(frame, instructions, (10, frame.shape[0] - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Show frame
                cv2.imshow(window_name, frame)
                
                # Save frame if requested
                if save_video and video_writer:
                    video_writer.write(frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save current frame
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    save_path = f'../logs/emotion_frame_{timestamp}.jpg'
                    cv2.imwrite(save_path, frame)
                    print(f"Frame saved to: {save_path}")
        
        finally:
            # Cleanup
            cap.release()
            if video_writer:
                video_writer.release()
            cv2.destroyAllWindows()
            
            if self.log_writer:
                # Close CSV file
                self.log_writer = None
                print(f"Emotion log saved to: {self.log_file}")
            
            print("Emotion detection stopped")

def main():
    """
    Main function to run the emotion detection system.
    """
    parser = argparse.ArgumentParser(description='Real-time Emotion Detection System')
    parser.add_argument('--model', type=str, default='../models/emotion_model_best.h5',
                       help='Path to emotion model file')
    parser.add_argument('--cascade', type=str, default='../utils/haarcascade_frontalface_default.xml',
                       help='Path to Haar Cascade file')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera index')
    parser.add_argument('--mediapipe', action='store_true',
                       help='Use MediaPipe for face detection')
    parser.add_argument('--log', action='store_true',
                       help='Enable emotion logging')
    parser.add_argument('--log-file', type=str, default=None,
                       help='Path to log file')
    parser.add_argument('--save-video', action='store_true',
                       help='Save video output')
    parser.add_argument('--video-path', type=str, default=None,
                       help='Path to save video file')
    parser.add_argument('--no-fps', action='store_true',
                       help='Hide FPS counter')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("REAL-TIME EMOTION DETECTION SYSTEM")
    print("=" * 60)
    
    try:
        # Initialize emotion detector
        detector = EmotionDetector(
            model_path=args.model,
            cascade_path=args.cascade,
            use_mediapipe=args.mediapipe
        )
        
        # Setup logging if requested
        if args.log:
            detector.setup_logging(args.log_file)
        
        # Run emotion detection
        detector.run(
            camera_index=args.camera,
            show_fps=not args.no_fps,
            save_video=args.save_video,
            video_path=args.video_path
        )
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
