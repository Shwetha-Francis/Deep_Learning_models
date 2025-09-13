# ---------------------------------------------------------
# INTRODUCTION:
# This program uses an LSTM (Long Short-Term Memory) network
# to classify movie reviews from the IMDB dataset as
# positive (1) or negative (0).
#
# Steps performed:
# 1. Load and pad IMDB movie review sequences
# 2. Build an embedding + LSTM model
# 3. Compile with Adam optimizer & binary crossentropy loss
# 4. Train and evaluate the model on test reviews
# 5. Plot training/validation loss and accuracy curves
# ---------------------------------------------------------
# --- Step 1: Load & Preprocess IMDB Dataset ---

import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
import matplotlib.pyplot as plt

np.random.seed(42)
tf.random.set_seed(42)


max_features = 10000  # top 10,000 most frequent words
maxlen = 200          # cut/pad sequences to 200 words


(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=max_features)# Load IMDB dataset


x_train = pad_sequences(x_train, maxlen=maxlen)# Pad sequences to ensure equal length
x_test = pad_sequences(x_test, maxlen=maxlen)

print(f"Training data shape: {x_train.shape}")
print(f"Testing data shape: {x_test.shape}")

# Build the model
lstm_model = Sequential([
    Embedding(input_dim=max_features, output_dim=128, input_length=maxlen),  # Embedding layer
    LSTM(64),                                                               # LSTM layer
    Dense(1, activation='sigmoid')                                          # Output layer
])

lstm_model.summary()# Show model summary

lstm_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])# Compile the model

# Train the model
lstm_history = lstm_model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=128,
    validation_data=(x_test, y_test)
)

# Plot training vs validation loss and accuracy
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(lstm_history.history['loss'], label='Train Loss')
plt.plot(lstm_history.history['val_loss'], label='Validation Loss')
plt.legend()
plt.title('LSTM Loss')

plt.subplot(1, 2, 2)
plt.plot(lstm_history.history['accuracy'], label='Train Accuracy')
plt.plot(lstm_history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.title('LSTM Accuracy')

plt.show()

# Final evaluation
test_loss, test_acc = lstm_model.evaluate(x_test, y_test, verbose=0)
print(f"Test Accuracy: {test_acc:.4f}")

# ---------------------------------------------------------
# CONCLUSION:
# The LSTM model successfully captures sequential dependencies
# and predicts sentiment with good accuracy (usually >85%).
#
# Observations:
# - Embedding layer converts words to dense vectors.
# - LSTM handles long-term dependencies better than simple RNNs.
# - Sigmoid activation outputs a probability (0 to 1) for binary classification.
#
# This experiment shows how deep learning can be applied to
# Natural Language Processing (NLP) tasks like sentiment analysis.
# ---------------------------------------------------------