"""
Emotion Detection CNN Model Training Script
============================================

This script trains a Convolutional Neural Network (CNN) for facial emotion recognition
using the FER-2013 dataset or custom dataset.

Author: AI Assistant
Date: 2026-03-29
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class EmotionTrainer:
    """
    A class to handle the training of emotion detection CNN model.
    """
    
    def __init__(self, input_shape=(48, 48, 1), num_classes=7):
        """
        Initialize the EmotionTrainer.
        
        Args:
            input_shape (tuple): Input image shape (height, width, channels)
            num_classes (int): Number of emotion classes
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        self.model = None
        self.history = None
        
    def load_fer2013_data(self, csv_path):
        """
        Load FER-2013 dataset from CSV file.
        
        Args:
            csv_path (str): Path to the FER-2013 CSV file
            
        Returns:
            tuple: (X_train, y_train), (X_test, y_test), (X_val, y_val)
        """
        print("Loading FER-2013 dataset...")
        
        # Read the CSV file
        data = pd.read_csv(csv_path)
        
        # Extract pixels and emotion labels
        pixels = data['pixels'].tolist()
        emotions = data['emotion'].tolist()
        
        # Convert pixel strings to numpy arrays
        images = []
        for pixel_sequence in pixels:
            face = [int(pixel) for pixel in pixel_sequence.split(' ')]
            face = np.asarray(face).reshape(48, 48)
            images.append(face)
        
        # Convert to numpy arrays
        images = np.array(images)
        emotions = np.array(emotions)
        
        # Normalize pixel values
        images = images.astype('float32') / 255.0
        
        # Reshape for CNN input (add channel dimension)
        images = images.reshape(images.shape[0], 48, 48, 1)
        
        # Convert labels to categorical
        emotions = to_categorical(emotions, num_classes=self.num_classes)
        
        # Split the data
        X_train, X_temp, y_train, y_temp = train_test_split(
            images, emotions, test_size=0.3, random_state=42, stratify=emotions
        )
        
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )
        
        print(f"Training set: {X_train.shape}")
        print(f"Validation set: {X_val.shape}")
        print(f"Test set: {X_test.shape}")
        
        return (X_train, y_train), (X_test, y_test), (X_val, y_val)
    
    def build_cnn_model(self):
        """
        Build the CNN architecture for emotion detection.
        
        Returns:
            tensorflow.keras.Model: Compiled CNN model
        """
        print("Building CNN model...")
        
        model = Sequential()
        
        # First Convolutional Block
        model.add(Conv2D(64, (3, 3), activation='relu', padding='same', 
                        input_shape=self.input_shape, name='conv1_1'))
        model.add(BatchNormalization(name='bn1_1'))
        model.add(Conv2D(64, (3, 3), activation='relu', padding='same', name='conv1_2'))
        model.add(BatchNormalization(name='bn1_2'))
        model.add(MaxPooling2D(pool_size=(2, 2), name='pool1'))
        model.add(Dropout(0.25, name='dropout1'))
        
        # Second Convolutional Block
        model.add(Conv2D(128, (3, 3), activation='relu', padding='same', name='conv2_1'))
        model.add(BatchNormalization(name='bn2_1'))
        model.add(Conv2D(128, (3, 3), activation='relu', padding='same', name='conv2_2'))
        model.add(BatchNormalization(name='bn2_2'))
        model.add(MaxPooling2D(pool_size=(2, 2), name='pool2'))
        model.add(Dropout(0.25, name='dropout2'))
        
        # Third Convolutional Block
        model.add(Conv2D(256, (3, 3), activation='relu', padding='same', name='conv3_1'))
        model.add(BatchNormalization(name='bn3_1'))
        model.add(Conv2D(256, (3, 3), activation='relu', padding='same', name='conv3_2'))
        model.add(BatchNormalization(name='bn3_2'))
        model.add(MaxPooling2D(pool_size=(2, 2), name='pool3'))
        model.add(Dropout(0.25, name='dropout3'))
        
        # Fourth Convolutional Block
        model.add(Conv2D(512, (3, 3), activation='relu', padding='same', name='conv4_1'))
        model.add(BatchNormalization(name='bn4_1'))
        model.add(Conv2D(512, (3, 3), activation='relu', padding='same', name='conv4_2'))
        model.add(BatchNormalization(name='bn4_2'))
        model.add(MaxPooling2D(pool_size=(2, 2), name='pool4'))
        model.add(Dropout(0.25, name='dropout4'))
        
        # Fully Connected Layers
        model.add(Flatten(name='flatten'))
        model.add(Dense(512, activation='relu', name='fc1'))
        model.add(BatchNormalization(name='bn_fc1'))
        model.add(Dropout(0.5, name='dropout_fc1'))
        model.add(Dense(256, activation='relu', name='fc2'))
        model.add(BatchNormalization(name='bn_fc2'))
        model.add(Dropout(0.5, name='dropout_fc2'))
        model.add(Dense(self.num_classes, activation='softmax', name='output'))
        
        # Compile the model
        optimizer = Adam(learning_rate=0.001)
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        
        # Print model summary
        model.summary()
        
        return model
    
    def create_data_generators(self, X_train, y_train, X_val, y_val):
        """
        Create data generators for training and validation with data augmentation.
        
        Args:
            X_train, y_train: Training data
            X_val, y_val: Validation data
            
        Returns:
            tuple: (train_generator, validation_generator)
        """
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            fill_mode='nearest'
        )
        
        # No augmentation for validation
        val_datagen = ImageDataGenerator()
        
        train_generator = train_datagen.flow(
            X_train, y_train,
            batch_size=64,
            shuffle=True
        )
        
        validation_generator = val_datagen.flow(
            X_val, y_val,
            batch_size=64,
            shuffle=False
        )
        
        return train_generator, validation_generator
    
    def train_model(self, train_generator, validation_generator, epochs=50, 
                   train_samples=None, val_samples=None):
        """
        Train the CNN model.
        
        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            epochs (int): Number of training epochs
            train_samples (int): Number of training samples
            val_samples (int): Number of validation samples
            
        Returns:
            History: Training history
        """
        print("Starting model training...")
        
        # Create callbacks
        callbacks = [
            # Save the best model
            ModelCheckpoint(
                '../models/emotion_model_best.h5',
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            
            # Early stopping
            EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Reduce learning rate on plateau
            ReduceLROnPlateau(
                monitor='val_accuracy',
                factor=0.2,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train the model
        if train_samples is None:
            train_samples = len(train_generator)
        if val_samples is None:
            val_samples = len(validation_generator)
        
        history = self.model.fit(
            train_generator,
            steps_per_epoch=train_samples,
            epochs=epochs,
            validation_data=validation_generator,
            validation_steps=val_samples,
            callbacks=callbacks,
            verbose=1
        )
        
        self.history = history
        
        # Save the final model
        self.model.save('../models/emotion_model_final.h5')
        print("Model saved to '../models/emotion_model_final.h5'")
        
        return history
    
    def evaluate_model(self, X_test, y_test):
        """
        Evaluate the trained model on test data.
        
        Args:
            X_test: Test images
            y_test: Test labels
            
        Returns:
            tuple: (test_loss, test_accuracy)
        """
        print("Evaluating model...")
        
        # Load the best model
        from tensorflow.keras.models import load_model
        best_model = load_model('../models/emotion_model_best.h5')
        
        # Evaluate on test set
        test_loss, test_accuracy = best_model.evaluate(X_test, y_test, verbose=0)
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        # Generate predictions
        y_pred = best_model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true = np.argmax(y_test, axis=1)
        
        # Print classification report
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred_classes, target_names=self.emotion_labels))
        
        # Plot confusion matrix
        self.plot_confusion_matrix(y_true, y_pred_classes)
        
        return test_loss, test_accuracy
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """
        Plot and save confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.emotion_labels,
                   yticklabels=self.emotion_labels)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('../models/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_training_history(self):
        """
        Plot and save training history.
        """
        if self.history is None:
            print("No training history available. Please train the model first.")
            return
        
        # Plot training & validation accuracy
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.history.history['accuracy'], label='Training Accuracy')
        plt.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)
        
        # Plot training & validation loss
        plt.subplot(1, 2, 2)
        plt.plot(self.history.history['loss'], label='Training Loss')
        plt.plot(self.history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('../models/training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    """
    Main function to run the training process.
    """
    print("=" * 60)
    print("EMOTION DETECTION MODEL TRAINING")
    print("=" * 60)
    
    # Initialize trainer
    trainer = EmotionTrainer()
    
    # Load data (you need to download FER-2013 dataset)
    # Download from: https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data
    csv_path = '../data/fer2013.csv'
    
    if not os.path.exists(csv_path):
        print(f"Error: Dataset file not found at {csv_path}")
        print("Please download the FER-2013 dataset and place it in the data folder.")
        print("Dataset available at: https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data")
        return
    
    # Load and split data
    (X_train, y_train), (X_test, y_test), (X_val, y_val) = trainer.load_fer2013_data(csv_path)
    
    # Build model
    model = trainer.build_cnn_model()
    
    # Create data generators
    train_gen, val_gen = trainer.create_data_generators(X_train, y_train, X_val, y_val)
    
    # Train model
    history = trainer.train_model(
        train_gen, val_gen,
        epochs=50,
        train_samples=len(X_train) // 64,
        val_samples=len(X_val) // 64
    )
    
    # Evaluate model
    test_loss, test_accuracy = trainer.evaluate_model(X_test, y_test)
    
    # Plot training history
    trainer.plot_training_history()
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print(f"Final Test Accuracy: {test_accuracy:.4f}")
    print("=" * 60)

if __name__ == "__main__":
    main()
