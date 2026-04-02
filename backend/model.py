import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models

def create_digit_cnn_model(input_shape=(28, 28, 1), num_classes=10):
    """
    Create CNN model for digit recognition (MNIST-style)
    Architecture: Conv → Pool → Conv → Pool → Dense
    """
    model = models.Sequential([
        # Input layer
        layers.Input(shape=input_shape),
        
        # Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Classifier
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def load_trained_model(model_path='models/digit_cnn_model.h5'):
    """Load pre-trained model"""
    model = keras.models.load_model(model_path)
    return model