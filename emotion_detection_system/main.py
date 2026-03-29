"""
Main Entry Point for Emotion Detection System
==============================================

This script provides a simple interface to run the emotion detection system
with common configurations.

Author: AI Assistant
Date: 2026-03-29
"""

import os
import sys
import argparse
from pathlib import Path

# Add src directory to path
src_path = Path(__file__).parent / "src"
sys.path.append(str(src_path))

def check_dependencies():
    """
    Check if required dependencies are installed.
    """
    required_packages = [
        'cv2',
        'tensorflow',
        'numpy',
        'pandas'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'tensorflow':
                import tensorflow
            elif package == 'numpy':
                import numpy
            elif package == 'pandas':
                import pandas
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\nInstall missing packages with:")
        print("pip install -r requirements.txt")
        return False
    
    print("✅ All required packages are installed")
    return True

def check_model():
    """
    Check if emotion model exists.
    """
    model_path = Path(__file__).parent / "models" / "emotion_model_best.h5"
    
    if model_path.exists():
        print(f"✅ Model found: {model_path}")
        return True
    else:
        print(f"❌ Model not found: {model_path}")
        print("\nOptions:")
        print("1. Train a new model: python src/train_emotion_model.py")
        print("2. Download a pre-trained model")
        print("3. Create sample model: python utils/download_models.py --sample-model")
        return False

def run_emotion_detection(args):
    """
    Run the emotion detection system.
    """
    try:
        from emotion_detector import EmotionDetector
        
        # Initialize detector
        detector = EmotionDetector(
            model_path=args.model,
            cascade_path=args.cascade,
            use_mediapipe=args.mediapipe
        )
        
        # Setup logging if requested
        if args.log:
            detector.setup_logging(args.log_file)
        
        # Run detection
        detector.run(
            camera_index=args.camera,
            show_fps=not args.no_fps,
            save_video=args.save_video,
            video_path=args.video_path
        )
        
    except Exception as e:
        print(f"❌ Error running emotion detection: {e}")
        return False
    
    return True

def run_training(args):
    """
    Run model training.
    """
    try:
        from train_emotion_model import main as train_main
        
        print("Starting model training...")
        train_main()
        
    except Exception as e:
        print(f"❌ Error during training: {e}")
        return False
    
    return True

def run_analysis(args):
    """
    Run emotion analysis.
    """
    try:
        from emotion_logger import main as analyze_main
        
        # Build command line args for emotion_logger
        sys.argv = ['emotion_logger.py', '--log-file', args.log_file]
        
        if args.plots:
            sys.argv.extend(['--plot-distribution', '--plot-timeline', '--plot-heatmap'])
        
        if args.report:
            sys.argv.append('--generate-report')
        
        if args.json:
            sys.argv.append('--export-json')
        
        analyze_main()
        
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        return False
    
    return True

def main():
    """
    Main entry point.
    """
    parser = argparse.ArgumentParser(
        description='Emotion Detection System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                          # Run emotion detection with defaults
  python main.py --train                  # Train a new model
  python main.py --analyze --plots        # Analyze logs with plots
  python main.py --mediapipe --log        # Use MediaPipe with logging
  python main.py --camera 1 --save-video  # Use camera 1 and save video
        """
    )
    
    # Mode selection
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument('--train', action='store_true',
                           help='Train emotion model')
    mode_group.add_argument('--analyze', action='store_true',
                           help='Analyze emotion logs')
    mode_group.add_argument('--setup', action='store_true',
                           help='Setup project (download dependencies)')
    
    # Detection options
    parser.add_argument('--model', type=str, 
                       default='models/emotion_model_best.h5',
                       help='Path to emotion model')
    parser.add_argument('--cascade', type=str,
                       default='utils/haarcascade_frontalface_default.xml',
                       help='Path to Haar Cascade file')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera index')
    parser.add_argument('--mediapipe', action='store_true',
                       help='Use MediaPipe for face detection')
    
    # Logging options
    parser.add_argument('--log', action='store_true',
                       help='Enable emotion logging')
    parser.add_argument('--log-file', type=str,
                       help='Path to log file')
    
    # Output options
    parser.add_argument('--save-video', action='store_true',
                       help='Save video output')
    parser.add_argument('--video-path', type=str,
                       help='Path to save video')
    parser.add_argument('--no-fps', action='store_true',
                       help='Hide FPS counter')
    
    # Analysis options
    parser.add_argument('--plots', action='store_true',
                       help='Generate analysis plots')
    parser.add_argument('--report', action='store_true',
                       help='Generate analysis report')
    parser.add_argument('--json', action='store_true',
                       help='Export to JSON')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("EMOTION DETECTION SYSTEM")
    print("=" * 60)
    
    # Change to project directory
    project_dir = Path(__file__).parent
    os.chdir(project_dir)
    
    # Setup mode
    if args.setup:
        print("Setting up project...")
        from utils.download_models import ModelDownloader
        downloader = ModelDownloader()
        downloader.setup_project()
        return 0
    
    # Training mode
    if args.train:
        if not check_dependencies():
            return 1
        
        success = run_training(args)
        return 0 if success else 1
    
    # Analysis mode
    if args.analyze:
        if not args.log_file:
            print("❌ Log file required for analysis. Use --log-file PATH")
            return 1
        
        if not check_dependencies():
            return 1
        
        success = run_analysis(args)
        return 0 if success else 1
    
    # Default: emotion detection mode
    print("Running emotion detection...")
    
    # Check dependencies
    if not check_dependencies():
        return 1
    
    # Check model
    if not check_model():
        return 1
    
    # Run emotion detection
    success = run_emotion_detection(args)
    
    if success:
        print("\n✅ Emotion detection completed successfully!")
    else:
        print("\n❌ Emotion detection failed!")
    
    return 0 if success else 1

if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n\n👋 Program interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)
