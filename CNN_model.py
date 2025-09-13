# ---------------------------------------------------------
# INTRODUCTION:
# This program builds and trains a Convolutional Neural Network (CNN)
# to classify images from the CIFAR-10 dataset (10 categories such as
# airplanes, cars, cats, dogs, etc.).
#
# Steps performed:
# 1. Load and normalize CIFAR-10 images
# 2. Build a CNN with Conv2D + MaxPooling + Dropout layers
# 3. Compile the model with Adam optimizer & categorical crossentropy
# 4. Train the model and evaluate accuracy on test data
# 5. Plot training/validation curves and visualize feature maps
# ---------------------------------------------------------


from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input,Conv2D, MaxPooling2D, Dropout, Flatten, Dense
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
import numpy as np


(x_train, y_train), (x_test, y_test) = cifar10.load_data()# Load CIFAR-10 dataset

x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0


y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

print(f"Training data shape: {x_train.shape}, Training labels shape: {y_train.shape}")

#Build & Compile CNN

cnn_model = Sequential([
    Input(shape=(32, 32, 3)),
    Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(32, 32, 3)),
    MaxPooling2D((2, 2)),
    Dropout(0.25),
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2)),
    Dropout(0.25),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')
])

cnn_model.summary()
cnn_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

#Train, Plot & Visualize

cnn_history = cnn_model.fit(x_train, y_train, epochs=10, batch_size=128, validation_data=(x_test, y_test))

# Plot training curves
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(cnn_history.history['loss'], label='Train Loss')
plt.plot(cnn_history.history['val_loss'], label='Validation Loss')
plt.legend()
plt.title('CNN Loss')

plt.subplot(1, 2, 2)
plt.plot(cnn_history.history['accuracy'], label='Train Accuracy')
plt.plot(cnn_history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.title('CNN Accuracy')

plt.show()

# Visualize feature maps from first conv layer
_ = cnn_model.predict(x_test[:1])  # Call the model once to define inputs
layer_outputs = [layer.output for layer in cnn_model.layers if 'conv' in layer.name]
activation_model = Model(inputs=cnn_model.input, outputs=layer_outputs)

image = np.expand_dims(x_test[0], axis=0)
activations = activation_model.predict(image)

plt.figure(figsize=(12, 6))
for i in range(6):  # Show first 6 feature maps
    plt.subplot(1, 6, i+1)
    plt.imshow(activations[0][0, :, :, i], cmap='viridis')
    plt.axis('off')
plt.suptitle('Feature Maps from First Conv Layer')
plt.show()

# ---------------------------------------------------------
# CONCLUSION:
# The CNN learns to classify CIFAR-10 images with reasonable accuracy
# (typically 70-80% with this small architecture).
#
# Observations:
# - CNN extracts spatial features using convolution filters.
# - MaxPooling reduces dimensionality and computation.
# - Dropout helps prevent overfitting.
# - Feature map visualization shows what the network is learning.
#
# This demonstrates the power of CNNs for image classification tasks.
# ---------------------------------------------------------