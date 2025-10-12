#!/usr/bin/env python3
"""
Robust Art Style Classification Training Pipeline
Handles corrupted images gracefully
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, applications
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import gradio as gr
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_DIR = Path('wikiart')
MODEL_DIR = Path('outputs/models')
MODEL_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_STAGE1 = 10
EPOCHS_STAGE2 = 20

def clean_dataset():
    """Remove corrupted images from dataset"""
    print("Cleaning dataset - removing corrupted images...")
    
    corrupted_count = 0
    total_count = 0
    
    for style_dir in DATA_DIR.iterdir():
        if style_dir.is_dir():
            print(f"Checking {style_dir.name}...")
            for img_file in style_dir.glob('*.jpg'):
                total_count += 1
                try:
                    # Try to load and verify the image
                    img = tf.keras.preprocessing.image.load_img(img_file)
                    img_array = tf.keras.preprocessing.image.img_to_array(img)
                    # Check if image has valid dimensions
                    if img_array.shape[0] == 0 or img_array.shape[1] == 0:
                        raise ValueError("Invalid image dimensions")
                except Exception as e:
                    print(f"Removing corrupted image: {img_file} - {str(e)}")
                    img_file.unlink()
                    corrupted_count += 1
    
    print(f"Removed {corrupted_count} corrupted images out of {total_count} total images")
    return corrupted_count

def create_data_generators():
    """Create data generators with error handling"""
    print("Creating data generators...")
    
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
    
    # Only rescaling for validation
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )
    
    # Training generator
    train_gen = train_datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    
    # Validation generator
    val_gen = val_datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )
    
    return train_gen, val_gen

def build_model(num_classes):
    """Build ResNet50 model with transfer learning"""
    print("Building ResNet50 model with transfer learning...")
    
    # Load pre-trained ResNet50
    try:
        base_model = ResNet50(
            include_top=False,
            weights='imagenet',
            input_shape=IMAGE_SIZE + (3,)
        )
        print("Successfully loaded pretrained ResNet50")
    except Exception as e:
        print(f"Failed to load pretrained weights: {e}")
        print("Using ResNet50 without pretrained weights...")
        base_model = ResNet50(
            include_top=False,
            weights=None,
            input_shape=IMAGE_SIZE + (3,)
        )
    
    # Freeze base model layers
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
    
    print("Model summary:")
    model.summary()
    
    return model, base_model

def train_model(model, train_gen, val_gen, base_model):
    """Train the model in two stages"""
    print("Starting training...")
    
    # Callbacks
    early_stopping = EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7
    )
    
    model_checkpoint = ModelCheckpoint(
        str(MODEL_DIR / 'best_model_stage1.h5'),
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    # Stage 1: Train only the top layers (frozen base)
    print("\nStage 1: Training top layers (frozen base)...")
    history1 = model.fit(
        train_gen,
        epochs=EPOCHS_STAGE1,
        validation_data=val_gen,
        callbacks=[early_stopping, reduce_lr, model_checkpoint],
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
    
    model_checkpoint2 = ModelCheckpoint(
        str(MODEL_DIR / 'best_model_stage2.h5'),
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    history2 = model.fit(
        train_gen,
        epochs=EPOCHS_STAGE2,
        validation_data=val_gen,
        callbacks=[early_stopping, reduce_lr, model_checkpoint2],
        verbose=1
    )
    
    return history1, history2

def evaluate_model(model, val_gen):
    """Evaluate model performance"""
    print("Evaluating model...")
    
    # Get predictions
    predictions = model.predict(val_gen)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = val_gen.classes
    
    # Get class names
    class_names = list(val_gen.class_indices.keys())
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(true_classes, predicted_classes, target_names=class_names))
    
    # Confusion matrix
    cm = confusion_matrix(true_classes, predicted_classes)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(str(MODEL_DIR / 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    return class_names

def save_model_and_classes(model, class_names):
    """Save the trained model and class names"""
    print("Saving model and class names...")
    
    # Save model
    model_path = MODEL_DIR / 'art_style_resnet50.h5'
    model.save(str(model_path))
    print(f"Model saved to: {model_path}")
    
    # Save class names
    class_names_path = MODEL_DIR / 'class_names.txt'
    with open(str(class_names_path), 'w') as f:
        for name in class_names:
            f.write(f"{name}\n")
    print(f"Class names saved to: {class_names_path}")

def create_gradio_interface():
    """Create Gradio interface for testing"""
    print("Creating Gradio interface...")
    
    # Load model and class names
    model_path = MODEL_DIR / 'art_style_resnet50.h5'
    class_names_path = MODEL_DIR / 'class_names.txt'
    
    if not model_path.exists() or not class_names_path.exists():
        print("Model or class names not found. Please train the model first.")
        return None
    
    model = keras.models.load_model(str(model_path))
    
    with open(str(class_names_path), 'r') as f:
        class_names = [line.strip() for line in f.readlines()]
    
    def predict_art_style(image):
        """Predict art style from image"""
        if image is None:
            return "Please upload an image"
        
        # Preprocess image
        img = tf.keras.preprocessing.image.load_img(image, target_size=IMAGE_SIZE)
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        
        # Make prediction
        predictions = model.predict(img_array)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class_idx] * 100
        
        predicted_style = class_names[predicted_class_idx]
        
        return f"{predicted_style} (confidence: {confidence:.1f}%)"
    
    # Create Gradio interface
    interface = gr.Interface(
        fn=predict_art_style,
        inputs=gr.Image(type="filepath", label="Upload Art Image"),
        outputs=gr.Textbox(label="Predicted Art Style"),
        title="Art Style Classification",
        description="Upload an image of a painting to classify its art style using deep learning.",
        examples=[
            ["examples/van_gogh_starry_night.jpg"],
            ["examples/monet_water_lilies.jpg"],
            ["examples/picasso_guernica.jpg"]
        ]
    )
    
    return interface

def main():
    """Main training pipeline"""
    print("Art Style Classification Training Pipeline")
    print("=" * 50)
    
    # Check if dataset exists
    if not DATA_DIR.exists():
        print(f"Dataset directory {DATA_DIR} not found!")
        return None
    
    # Clean dataset first
    clean_dataset()
    
    # Create data generators
    train_gen, val_gen = create_data_generators()
    
    # Get number of classes
    num_classes = len(train_gen.class_indices)
    print(f"Found {num_classes} art styles:")
    for style, idx in train_gen.class_indices.items():
        count = len(list((DATA_DIR / style).glob('*.jpg')))
        print(f"   - {style}: {count} images")
    
    # Build model
    model, base_model = build_model(num_classes)
    
    # Train model
    history1, history2 = train_model(model, train_gen, val_gen, base_model)
    
    # Evaluate model
    class_names = evaluate_model(model, val_gen)
    
    # Save model and classes
    save_model_and_classes(model, class_names)
    
    # Create Gradio interface
    interface = create_gradio_interface()
    
    print("\nTraining completed successfully!")
    print("You can now test the model using the Gradio interface.")
    
    return interface

if __name__ == "__main__":
    interface = main()
    if interface:
        interface.launch(share=True)
