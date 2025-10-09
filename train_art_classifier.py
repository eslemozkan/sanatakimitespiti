#!/usr/bin/env python3
"""
Art Style Classification - Complete Training Pipeline
Uses WikiArt dataset to classify paintings by art style
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import gradio as gr

print("Art Style Classification Training Pipeline")
print("=" * 50)

# Configuration
DATA_DIR = Path('wikiart')
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_STAGE1 = 10  # Frozen base training
EPOCHS_STAGE2 = 10  # Fine-tuning
OUTPUT_DIR = Path('outputs/models')
MODEL_PATH = OUTPUT_DIR / 'art_style_resnet50.h5'
CLASS_NAMES_PATH = OUTPUT_DIR / 'class_names.json'
SEED = 42

# Create output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Set random seeds for reproducibility
tf.random.set_seed(SEED)
np.random.seed(SEED)

def check_dataset():
    """Check if WikiArt dataset exists and show structure"""
    if not DATA_DIR.exists():
        print(f"Dataset not found at: {DATA_DIR}")
        print("Please download WikiArt dataset first:")
        print("   - Run: python download_dataset.py")
        print("   - Or manually download from: https://www.kaggle.com/datasets/cdminix/wikiart")
        return False
    
    # List available art styles
    styles = [d.name for d in DATA_DIR.iterdir() if d.is_dir()]
    print(f"Found {len(styles)} art styles:")
    for style in sorted(styles):
        count = len(list((DATA_DIR / style).glob('*.jpg')))
        print(f"   - {style}: {count} images")
    
    return True

def create_data_generators():
    """Create data generators with augmentation"""
    
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        brightness_range=[0.8, 1.2],
        validation_split=0.2
    )
    
    # No augmentation for validation
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )
    
    # Training generator
    train_generator = train_datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        seed=SEED
    )
    
    # Validation generator
    val_generator = val_datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        seed=SEED
    )
    
    return train_generator, val_generator

def build_model(num_classes: int):
    """Build ResNet50 model with transfer learning"""
    
    print("Building ResNet50 model with transfer learning...")
    
    # Load pre-trained ResNet50
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=IMAGE_SIZE + (3,)
    )
    
    # Freeze base model initially
    base_model.trainable = False
    
    # Add custom classification head
    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"Model summary:")
    model.summary()
    
    return model, base_model

def train_model(model, train_gen, val_gen, base_model):
    """Train the model in two stages"""
    
    print("Starting training...")
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7
        )
    ]
    
    # Stage 1: Train only the top layers (frozen base)
    print("\nStage 1: Training top layers (frozen base)...")
    history1 = model.fit(
        train_gen,
        epochs=EPOCHS_STAGE1,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    # Stage 2: Fine-tune the entire model
    print("\nStage 2: Fine-tuning entire model...")
    base_model.trainable = True
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history2 = model.fit(
        train_gen,
        epochs=EPOCHS_STAGE2,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    return history1, history2

def evaluate_model(model, val_gen, class_names):
    """Evaluate model and show results"""
    
    print("\nEvaluating model...")
    
    # Get predictions
    val_gen.reset()
    predictions = model.predict(val_gen, verbose=1)
    predicted_classes = np.argmax(predictions, axis=1)
    
    # Get true labels
    true_classes = val_gen.classes
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(true_classes, predicted_classes, target_names=class_names))
    
    # Confusion matrix
    cm = confusion_matrix(true_classes, predicted_classes)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - Art Style Classification')
    plt.xlabel('Predicted Style')
    plt.ylabel('True Style')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Calculate accuracy
    accuracy = np.mean(predicted_classes == true_classes)
    print(f"\nFinal Accuracy: {accuracy:.2%}")
    
    return accuracy

def save_model_and_classes(model, class_names):
    """Save trained model and class names"""
    
    print("\nSaving model and class names...")
    
    # Save model
    model.save(MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")
    
    # Save class names
    with open(CLASS_NAMES_PATH, 'w', encoding='utf-8') as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)
    print(f"Class names saved to: {CLASS_NAMES_PATH}")

def create_gradio_interface(model, class_names):
    """Create Gradio interface for testing"""
    
    def predict_art_style(image):
        """Predict art style from uploaded image"""
        if image is None:
            return "Lütfen bir resim yükleyin", {}
        
        # Preprocess image
        img = tf.image.resize(image, IMAGE_SIZE)
        img = tf.expand_dims(img, 0)
        img = img / 255.0
        
        # Make prediction
        predictions = model.predict(img, verbose=0)[0]
        
        # Get top prediction
        top_idx = np.argmax(predictions)
        top_style = class_names[top_idx]
        confidence = predictions[top_idx]
        
        # Create results dictionary
        results = {class_names[i]: float(predictions[i]) for i in range(len(class_names))}
        
        return f"{top_style} (%{confidence*100:.1f} güven)", results
    
    # Create Gradio interface
    interface = gr.Interface(
        fn=predict_art_style,
        inputs=gr.Image(type="numpy", label="Tablo Resmi Yükleyin"),
        outputs=[
            gr.Textbox(label="Tahmin"),
            gr.Label(num_top_classes=5, label="Tüm Olasılıklar")
        ],
        title="Sanat Akimi Tespiti",
        description="Bir tablo resmi yükleyin, hangi sanat akımına ait olduğunu öğrenin!",
        examples=None,
        theme="default"
    )
    
    return interface

def main():
    """Main training pipeline"""
    
    # Check dataset
    if not check_dataset():
        return
    
    # Create data generators
    print("\nCreating data generators...")
    train_gen, val_gen = create_data_generators()
    
    # Get class names
    class_names = list(train_gen.class_indices.keys())
    print(f"Art styles: {class_names}")
    
    # Build model
    model, base_model = build_model(len(class_names))
    
    # Train model
    history1, history2 = train_model(model, train_gen, val_gen, base_model)
    
    # Evaluate model
    accuracy = evaluate_model(model, val_gen, class_names)
    
    # Save model
    save_model_and_classes(model, class_names)
    
    # Create Gradio interface
    print("\nCreating Gradio interface...")
    interface = create_gradio_interface(model, class_names)
    
    print("\nTraining completed successfully!")
    print(f"Final accuracy: {accuracy:.2%}")
    print(f"Model saved to: {MODEL_PATH}")
    print("\nTo test the model, run:")
    print("   interface.launch()")
    
    return interface

if __name__ == "__main__":
    interface = main()
