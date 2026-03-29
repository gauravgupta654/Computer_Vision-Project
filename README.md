# Computer Vision Project: Real-Time Emotion Detection System

Welcome to the Computer Vision Project! This project is a **Real-Time Emotion Detection System**. It uses your computer's webcam to look at people's faces and automatically figure out what emotion they are feeling right now. 

## 🌟 What Does This Project Do?
The system can detect faces in a live video feed and classify their expressions into one of 7 basic emotions:
- 😊 **Happy**
- 😢 **Sad**
- 😠 **Angry**
- 😲 **Surprise**
- 😨 **Fear**
- 🤢 **Disgust**
- 😐 **Neutral**

It is smart enough to look at **multiple faces at the same time** and analyze each person's emotion individually!

---

## 🛠️ Tools and Technologies Used

This project was built using modern tools and techniques in Artificial Intelligence and Computer Vision. Here is a simple breakdown of what we used:

### 1. Programming Language
- **Python**: The core programming language used to write all the logic and bring the system together.

### 2. Computer Vision Tools
- **OpenCV**: A powerful tool used to turn on the webcam, capture the live video feed, and draw boxes around the detected faces. It uses a technique called *Haar Cascades* to find faces quickly.
- **MediaPipe**: An advanced AI tool by Google. We use it as an alternative way to detect faces because it is highly accurate and smooth.

### 3. Artificial Intelligence & Deep Learning
- **TensorFlow & Keras**: These are the "brain-building" tools. We used them to create the AI model that actually recognizes the emotions from the faces.
- **Convolutional Neural Network (CNN)**: This is the specific deep learning technique we used. Think of a CNN as a virtual eye that learns to recognize patterns (like a smile or a frown) by looking at thousands of examples. 
- **FER-2013 Dataset**: The AI model had to learn from somewhere! We used a massive dataset containing over 35,000 pictures of faces showing different emotions to "teach" our AI.

### 4. Data Analysis
- **Pandas & Matplotlib** *(in the logging tool)*: Used to save the emotion records into files and draw beautiful charts (like timelines and heatmaps) to understand how emotions changed over time.

---

## 🚀 How to Explore the Project

The main source code and its detailed documentation are located inside the `emotion_detection_system` folder. 

If you want to run the project or train the AI model yourself, please open the `emotion_detection_system` folder and read the `README.md` file inside it for step-by-step instructions.

### Quick Start (Summary)
1. Open your terminal or command prompt.
2. Go into the project folder: `cd emotion_detection_system`
3. Install the required tools: `pip install -r requirements.txt`
4. Run the detector: `python src/emotion_detector.py`

Enjoy exploring the world of Computer Vision and Artificial Intelligence!
