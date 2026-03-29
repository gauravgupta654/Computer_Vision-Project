"""
Download Utility Scripts
========================

This script helps download necessary files and models for the emotion detection system.

Author: AI Assistant
Date: 2026-03-29
"""

import os
import urllib.request
import zipfile
import tarfile
from pathlib import Path
import sys

class ModelDownloader:
    """
    Utility class to download models and datasets.
    """
    
    def __init__(self, base_dir=None):
        """
        Initialize the downloader.
        
        Args:
            base_dir (str): Base directory for downloads
        """
        if base_dir is None:
            self.base_dir = Path(__file__).parent.parent
        else:
            self.base_dir = Path(base_dir)
        
        # Ensure directories exist
        self.models_dir = self.base_dir / "models"
        self.data_dir = self.base_dir / "data"
        self.utils_dir = self.base_dir / "utils"
        
        for directory in [self.models_dir, self.data_dir, self.utils_dir]:
            directory.mkdir(exist_ok=True)
    
    def download_haar_cascade(self):
        """
        Download OpenCV Haar Cascade file for face detection.
        """
        print("Downloading Haar Cascade file...")
        
        # The Haar Cascade file is usually included with OpenCV
        # This function copies it from OpenCV installation
        try:
            import cv2
            
            # Path to OpenCV data directory
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            
            if os.path.exists(cascade_path):
                # Copy to utils directory
                import shutil
                dest_path = self.utils_dir / 'haarcascade_frontalface_default.xml'
                shutil.copy2(cascade_path, dest_path)
                print(f"Haar Cascade copied to: {dest_path}")
                return True
            else:
                print("Haar Cascade file not found in OpenCV installation")
                return False
                
        except ImportError:
            print("OpenCV not installed. Please install it first:")
            print("pip install opencv-python")
            return False
    
    def download_fer2013_info(self):
        """
        Provide information about downloading FER-2013 dataset.
        """
        print("\n" + "="*60)
        print("FER-2013 DATASET DOWNLOAD INSTRUCTIONS")
        print("="*60)
        print("\nThe FER-2013 dataset is available on Kaggle:")
        print("URL: https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data")
        print("\nSteps to download:")
        print("1. Create a Kaggle account (free)")
        print("2. Go to the competition page above")
        print("3. Click 'Download All' or download 'fer2013.csv'")
        print("4. Place 'fer2013.csv' in the data/ directory")
        print("\nAlternative sources:")
        print("- GitHub: Search for 'fer2013 dataset'")
        print("- Academic repositories")
        print("\nDataset details:")
        print("- 35,887 grayscale images (48x48 pixels)")
        print("- 7 emotion classes")
        print("- ~28MB file size")
        print("="*60)
    
    def create_sample_model(self):
        """
        Create a simple placeholder model for testing (not trained).
        """
        print("Creating sample model structure...")
        
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Dropout
            
            # Create a simple model (not trained)
            model = Sequential([
                Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
                MaxPooling2D((2, 2)),
                Conv2D(64, (3, 3), activation='relu'),
                MaxPooling2D((2, 2)),
                Conv2D(64, (3, 3), activation='relu'),
                Flatten(),
                Dense(64, activation='relu'),
                Dropout(0.5),
                Dense(7, activation='softmax')
            ])
            
            model.compile(optimizer='adam',
                         loss='categorical_crossentropy',
                         metrics=['accuracy'])
            
            # Save the untrained model
            model_path = self.models_dir / 'emotion_model_sample.h5'
            model.save(model_path)
            
            print(f"Sample model created at: {model_path}")
            print("Note: This is an untrained model for testing structure only.")
            print("For actual emotion detection, train with FER-2013 dataset.")
            
            return True
            
        except ImportError:
            print("TensorFlow not installed. Cannot create sample model.")
            return False
    
    def setup_project(self):
        """
        Complete project setup.
        """
        print("Setting up Emotion Detection Project...")
        print(f"Base directory: {self.base_dir}")
        
        success_count = 0
        total_tasks = 3
        
        # Download Haar Cascade
        if self.download_haar_cascade():
            success_count += 1
        
        # Create sample model
        if self.create_sample_model():
            success_count += 1
        
        # Provide dataset info
        self.download_fer2013_info()
        success_count += 1  # This always "succeeds" as it's just info
        
        print(f"\nSetup completed: {success_count}/{total_tasks} tasks successful")
        
        if success_count == total_tasks:
            print("\n✅ Project setup complete!")
            print("\nNext steps:")
            print("1. Download FER-2013 dataset (see instructions above)")
            print("2. Train the model: python src/train_emotion_model.py")
            print("3. Run emotion detection: python src/emotion_detector.py")
        else:
            print("\n⚠️  Some setup tasks failed. Check the messages above.")

def main():
    """
    Main function for downloading utilities.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Download models and datasets for emotion detection')
    parser.add_argument('--base-dir', type=str, 
                       help='Base directory for the project')
    parser.add_argument('--cascade-only', action='store_true',
                       help='Download only Haar Cascade file')
    parser.add_argument('--sample-model', action='store_true',
                       help='Create sample model only')
    parser.add_argument('--dataset-info', action='store_true',
                       help='Show dataset download info only')
    
    args = parser.parse_args()
    
    downloader = ModelDownloader(args.base_dir)
    
    if args.cascade_only:
        downloader.download_haar_cascade()
    elif args.sample_model:
        downloader.create_sample_model()
    elif args.dataset_info:
        downloader.download_fer2013_info()
    else:
        downloader.setup_project()

if __name__ == "__main__":
    main()
