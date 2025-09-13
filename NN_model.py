# ---------------------------------------------------------
# INTRODUCTION:
# This program builds and trains a simple Feedforward Neural
# Network (Fully Connected Network) to classify handwritten
# digits (0-9) from the MNIST dataset.
#
# Steps performed:
# 1. Load and preprocess the dataset (normalize and one-hot encode)
# 2. Build a neural network with 2 hidden layers using ReLU
# 3. Compile the model with Adam optimizer & categorical crossentropy
# 4. Train the model and evaluate accuracy on test data
# 5. Plot training/validation loss and accuracy curves
# ---------------------------------------------------------


import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt

#load dataset
np.random.seed(42)# Set seed for reproducibility
tf.random.set_seed(42)


(x_train, y_train), (x_test, y_test) = mnist.load_data()# Load MNIST dataset

x_train = x_train.reshape(-1, 28*28) / 255.0# Flatten (28x28 -> 784) and normalize to [0, 1]
x_test = x_test.reshape(-1, 28*28) / 255.0


y_train = to_categorical(y_train, 10)# One-hot encode labels
y_test = to_categorical(y_test, 10)

print(f"Training data shape: {x_train.shape}, Training labels shape: {y_train.shape}")

#Build & Compile

nn_model = Sequential([
    Dense(128, activation='relu', input_shape=(784,)),  # Hidden layer 1
    Dense(64, activation='relu'),                      # Hidden layer 2
    Dense(10, activation='softmax')                    # Output layer (10 classes)
])

nn_model.summary()
nn_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

#Train & Plot Results

nn_history = nn_model.fit(x_train, y_train, epochs=10, batch_size=128, validation_data=(x_test, y_test))

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(nn_history.history['loss'], label='Train Loss')
plt.plot(nn_history.history['val_loss'], label='Validation Loss')
plt.legend()
plt.title('NN Loss')

plt.subplot(1, 2, 2)
plt.plot(nn_history.history['accuracy'], label='Train Accuracy')
plt.plot(nn_history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.title('NN Accuracy')

plt.show()

# ---------------------------------------------------------
# CONCLUSION:
# The trained model successfully classifies handwritten digits
# with good accuracy (usually >95% on test data).
#
# Observations:
# - Training/validation curves help detect overfitting.
# - ReLU activation improves learning in hidden layers.
# - Softmax is used to output probabilities for 10 classes.
#
# This experiment demonstrates the basic deep learning workflow:
# data preprocessing → model building → training → evaluation.
# ---------------------------------------------------------