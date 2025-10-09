#!/usr/bin/env python3
"""
Art Style Classification Training Script
Run this to train the model and save artifacts for app.py
"""

import os
import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import resnet50
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import gradio as gr

print("TensorFlow version:", tf.__version__)

# Config
DATA_DIR = Path('wikiart')
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_STAGE1 = 5
EPOCHS_STAGE2 = 5
OUTPUT_DIR = Path('outputs/models')
MODEL_PATH = OUTPUT_DIR / 'art_style_resnet50.keras'
CLASS_NAMES_PATH = OUTPUT_DIR / 'class_names.json'
SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_DIR.exists():
    print(f"ERROR: Data directory not found: {DATA_DIR}")
    print("Please place your wikiart/ folder in the project root.")
    exit(1)

print("Loading datasets...")
# Load datasets using tf.keras.utils
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
)

class_names: List[str] = train_ds.class_names
print('Classes found:', class_names)

# Save class names for app.py
with open(CLASS_NAMES_PATH, 'w', encoding='utf-8') as f:
    json.dump(class_names, f, ensure_ascii=False, indent=2)

# Performance optimizations
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.shuffle(1000).prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

print("Building model...")
# Augmentation and preprocessing
preprocess = resnet50.preprocess_input

data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
])

# Build model - try without pretrained weights first, then fallback
try:
    print("Attempting to load pretrained ResNet50...")
    base_model = resnet50.ResNet50(include_top=False, weights='imagenet', input_shape=IMAGE_SIZE + (3,))
    print("Successfully loaded pretrained ResNet50")
except Exception as e:
    print(f"Failed to load pretrained weights: {e}")
    print("Using ResNet50 without pretrained weights...")
    base_model = resnet50.ResNet50(include_top=False, weights=None, input_shape=IMAGE_SIZE + (3,))

base_model.trainable = False

global_avg = layers.GlobalAveragePooling2D()
dropout = layers.Dropout(0.2)
dense = layers.Dense(len(class_names), activation='softmax')

inputs = keras.Input(shape=IMAGE_SIZE + (3,))
x = data_augmentation(inputs)
x = preprocess(x)
x = base_model(x, training=False)
x = global_avg(x)
x = dropout(x)
outputs = dense(x)

model = keras.Model(inputs, outputs)
print("Model built successfully!")
model.summary()

model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("Starting training stage 1 (frozen base)...")
# Train stage 1 (frozen base)
callbacks = [
    keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor='val_accuracy')
]

history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_STAGE1,
    callbacks=callbacks,
    verbose=1
)

print("Starting fine-tuning stage 2...")
# Fine-tune: unfreeze last blocks
base_model.trainable = True
# Freeze first 100 layers to avoid overfitting / speed up
for layer in base_model.layers[:100]:
    layer.trainable = False

model.compile(optimizer=keras.optimizers.Adam(1e-4),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_STAGE2,
    callbacks=callbacks,
    verbose=1
)

print("Evaluating model...")
# Evaluate
val_images, val_labels = next(iter(val_ds.unbatch().batch(512)))
probs = model.predict(val_images, verbose=0)
preds = np.argmax(probs, axis=1)

print("\nClassification Report:")
print(classification_report(val_labels, preds, target_names=class_names))

# Save model and class names
print("Saving model...")
# Save only the weights to avoid serialization issues
model.save_weights(MODEL_PATH.with_suffix('.weights'))
# Also save the full model in a different format
model.save(MODEL_PATH.with_suffix('.h5'))
with open(CLASS_NAMES_PATH, 'w', encoding='utf-8') as f:
    json.dump(class_names, f, ensure_ascii=False, indent=2)

print(f"Model saved to: {MODEL_PATH}")
print(f"Class names saved to: {CLASS_NAMES_PATH}")
print("Training complete! You can now run app.py to use the Gradio interface.")
