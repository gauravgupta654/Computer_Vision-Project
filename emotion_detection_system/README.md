# Real-time Emotion Detection System

A comprehensive computer vision project that detects and classifies human facial emotions in real-time using webcam feed. This system combines OpenCV for face detection, TensorFlow/Keras for deep learning-based emotion classification, and provides extensive logging and analysis capabilities.

## 🎯 Features

- **Real-time Emotion Detection**: Detects 7 different emotions from live webcam feed
- **Multiple Face Detection**: Can detect and classify emotions for multiple faces simultaneously
- **High Accuracy CNN Model**: Custom-trained convolutional neural network for emotion classification
- **Dual Face Detection Options**: OpenCV Haar Cascade or MediaPipe for face detection
- **Emotion Logging**: Comprehensive logging system with timestamp and confidence scores
- **Data Analytics**: Built-in tools for emotion analysis and visualization
- **Video Recording**: Optional video recording of emotion detection sessions
- **Cross-platform**: Works on Windows, macOS, and Linux

## 🎭 Detected Emotions

The system can detect the following 7 emotions:

1. **Happy** 😊
2. **Sad** 😢
3. **Angry** 😠
4. **Surprise** 😲
5. **Fear** 😨
6. **Disgust** 🤢
7. **Neutral** 😐

## 📁 Project Structure

```
emotion_detection_system/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── src/                         # Source code
│   ├── train_emotion_model.py   # Model training script
│   ├── emotion_detector.py      # Real-time detection main script
│   └── emotion_logger.py        # Logging and analytics
├── models/                      # Trained models directory
│   ├── emotion_model_best.h5    # Best trained model
│   ├── emotion_model_final.h5   # Final trained model
│   ├── confusion_matrix.png     # Model evaluation
│   └── training_history.png     # Training plots
├── data/                        # Dataset directory
│   └── fer2013.csv             # FER-2013 dataset
├── logs/                        # Logs and analysis output
│   ├── emotion_log_*.csv        # Emotion detection logs
│   └── analysis/                # Analysis results
└── utils/                       # Utility files
    └── haarcascade_frontalface_default.xml  # OpenCV cascade file
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Clone or download the project
cd emotion_detection_system

# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Pre-trained Model (Quick Start)

For quick testing without training, you can:

1. Download a pre-trained emotion model (you'll need to train or find one)
2. Place it in the `models/` directory as `emotion_model_best.h5`
3. Skip to step 4

### 3. Train Custom Model (Optional)

If you want to train your own model:

```bash
# Download FER-2013 dataset from Kaggle
# https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data
# Place fer2013.csv in the data/ directory

# Train the model
cd src
python train_emotion_model.py
```

The training process will:
- Load and preprocess the FER-2013 dataset
- Build and train a CNN architecture
- Save the best model to `models/emotion_model_best.h5`
- Generate training plots and confusion matrix

### 4. Run Real-time Emotion Detection

```bash
# Basic usage
cd src
python emotion_detector.py

# With logging enabled
python emotion_detector.py --log

# With MediaPipe face detection (better accuracy)
python emotion_detector.py --mediapipe --log

# Save video output
python emotion_detector.py --log --save-video

# Custom camera index
python emotion_detector.py --camera 1 --log
```

### 5. Analyze Emotion Data

```bash
# Generate analysis report
python emotion_logger.py --log-file ../logs/emotion_log_20260329_214500.csv --generate-report

# Generate all plots
python emotion_logger.py --log-file ../logs/emotion_log_20260329_214500.csv --plot-distribution --plot-timeline --plot-heatmap

# Export to JSON
python emotion_logger.py --log-file ../logs/emotion_log_20260329_214500.csv --export-json
```

## 📋 Command Line Options

### Emotion Detector (`emotion_detector.py`)

```bash
python emotion_detector.py [options]

Options:
  --model PATH           Path to emotion model file (default: ../models/emotion_model_best.h5)
  --cascade PATH         Path to Haar Cascade file
  --camera INDEX         Camera index (default: 0)
  --mediapipe            Use MediaPipe for face detection
  --log                  Enable emotion logging
  --log-file PATH        Path to log file
  --save-video           Save video output
  --video-path PATH      Path to save video file
  --no-fps               Hide FPS counter
```

### Emotion Logger (`emotion_logger.py`)

```bash
python emotion_logger.py --log-file PATH [options]

Options:
  --output-dir PATH      Output directory for analysis results
  --plot-distribution    Generate emotion distribution plots
  --plot-timeline        Generate emotion timeline plots
  --plot-heatmap         Generate emotion heatmap
  --generate-report      Generate text report
  --export-json          Export data to JSON format
  --merge FILES...       Merge multiple log files
  --merge-output PATH    Output path for merged log file
```

## 🛠️ Installation Guide

### Prerequisites

- Python 3.7 or higher
- Webcam or camera device
- Sufficient RAM (4GB+ recommended)
- Optional: NVIDIA GPU with CUDA support for faster training

### Step-by-Step Installation

1. **Install Python**
   ```bash
   # Download Python from https://www.python.org/downloads/
   # Ensure Python is added to PATH
   ```

2. **Install Git** (if not already installed)
   ```bash
   # Download Git from https://git-scm.com/downloads
   ```

3. **Setup Project**
   ```bash
   # Navigate to your desired directory
   cd Desktop/CV_Project
   
   # Create project directory (if not exists)
   mkdir emotion_detection_system
   cd emotion_detection_system
   ```

4. **Install Dependencies**
   ```bash
   # Install all required packages
   pip install -r requirements.txt
   
   # If you encounter issues with TensorFlow, try:
   pip install tensorflow==2.13.0 --upgrade
   ```

5. **Verify Installation**
   ```bash
   # Test OpenCV
   python -c "import cv2; print('OpenCV version:', cv2.__version__)"
   
   # Test TensorFlow
   python -c "import tensorflow as tf; print('TensorFlow version:', tf.__version__)"
   ```

## 📊 Model Architecture

The CNN model consists of:

1. **4 Convolutional Blocks** with Batch Normalization
2. **Max Pooling** for spatial dimensionality reduction
3. **Dropout Layers** for regularization
4. **2 Fully Connected Layers** with Batch Normalization
5. **Softmax Output Layer** for 7-class classification

### Model Details:
- **Input**: 48x48 grayscale face images
- **Architecture**: Conv2D → BatchNorm → ReLU → MaxPool → Dropout (repeated)
- **Parameters**: ~2.5M trainable parameters
- **Expected Accuracy**: 65-75% on FER-2013 test set

## 📈 Performance Metrics

### Expected Performance:
- **Inference Speed**: 20-30 FPS on CPU, 60+ FPS on GPU
- **Face Detection**: 10-15ms per frame
- **Emotion Classification**: 2-5ms per face
- **Memory Usage**: ~500MB RAM

### Optimization Features:
- **Emotion Smoothing**: Reduces flickering with temporal averaging
- **Confidence Thresholding**: Filters low-confidence predictions
- **Frame Skipping**: Optional for performance improvement

## 🔧 Troubleshooting

### Common Issues:

1. **Camera not found**
   ```bash
   # Try different camera indices
   python emotion_detector.py --camera 1
   python emotion_detector.py --camera 2
   ```

2. **Model file not found**
   ```bash
   # Ensure model is in the correct location
   ls models/emotion_model_best.h5
   
   # Or specify custom path
   python emotion_detector.py --model /path/to/your/model.h5
   ```

3. **OpenCV installation issues**
   ```bash
   # Uninstall and reinstall OpenCV
   pip uninstall opencv-python opencv-contrib-python
   pip install opencv-python==4.8.1.78 opencv-contrib-python==4.8.1.78
   ```

4. **TensorFlow GPU issues**
   ```bash
   # Install CPU version if GPU version causes problems
   pip install tensorflow==2.13.0
   ```

5. **MediaPipe not available**
   ```bash
   # Install MediaPipe separately
   pip install mediapipe==0.10.7
   ```

## 📚 Dataset Information

### FER-2013 Dataset:
- **Source**: Kaggle Facial Expression Recognition Challenge
- **Size**: 35,887 grayscale images (48x48 pixels)
- **Classes**: 7 emotions (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral)
- **Split**: Training (28,709), Public Test (3,589), Private Test (3,589)

### Download Instructions:
1. Visit: https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data
2. Download `fer2013.csv`
3. Place it in the `data/` directory

## 🎨 Customization

### Adding New Emotions:
1. Modify `emotion_labels` in training script
2. Update model output layer
3. Retrain with new dataset
4. Update colors in detector script

### Changing Model Architecture:
1. Edit `build_cnn_model()` in `train_emotion_model.py`
2. Adjust input shape if needed
3. Retrain the model

### Custom Face Detection:
1. Implement new detection method in `emotion_detector.py`
2. Update `detect_faces_*` methods
3. Ensure consistent output format

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- **FER-2013 Dataset**: Provided by Kaggle and original researchers
- **OpenCV**: Computer vision library
- **TensorFlow/Keras**: Deep learning framework
- **MediaPipe**: Face detection alternative

## 📞 Support

For issues and questions:

1. Check the troubleshooting section
2. Review the code comments
3. Create an issue with detailed description
4. Include system information and error messages

## 🎯 Future Enhancements

- [ ] Web-based interface
- [ ] Mobile app deployment
- [ ] Real-time emotion-based music recommendations
- [ ] Multi-person emotion tracking
- [ ] Emotion trend analysis
- [ ] Integration with IoT devices
- [ ] Cloud-based model serving
- [ ] Advanced data visualization dashboard

---

**Happy Coding! 🚀**

*Built with ❤️ using Python, OpenCV, and TensorFlow*
