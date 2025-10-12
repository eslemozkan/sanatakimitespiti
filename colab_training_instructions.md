# 🎨 Train Art Style Classifier on Google Colab

## Why Use Colab?
- ✅ **Free GPU** (Tesla T4) - 5-10x faster than CPU
- ✅ **1-2 hours** training time (vs 7-8 hours on your PC)
- ✅ **Automatic saving** - no risk of losing progress
- ✅ **Easy download** - get your trained model as a zip file

## Step-by-Step Instructions

### 1. Open Google Colab
- Go to [colab.research.google.com](https://colab.research.google.com)
- Sign in with your Google account
- Click "New Notebook"

### 2. Enable GPU
- Go to **Runtime** → **Change runtime type**
- Set **Hardware accelerator** to **GPU**
- Click **Save**

### 3. Copy and Run This Code

**Cell 1: Setup**
```python
# Install packages
!pip install kaggle kagglehub gradio

# Check GPU
import tensorflow as tf
print(f"GPU available: {tf.config.list_physical_devices('GPU')}")
```

**Cell 2: Upload Your Local Dataset**
```python
# Upload your local dataset to Colab
from google.colab import files
import zipfile
import os
from pathlib import Path

print("📁 Upload your local WikiArt dataset...")
print("1. On your PC: Right-click the 'wikiart' folder → 'Send to' → 'Compressed folder'")
print("2. Upload the zip file when prompted below")
print("3. This will be much faster than downloading again!")

# Upload the zip file
uploaded = files.upload()

# Extract the uploaded file
dataset_path = None
for filename in uploaded.keys():
    if filename.endswith('.zip'):
        print(f"📦 Extracting {filename}...")
        with zipfile.ZipFile(filename, 'r') as zip_ref:
            zip_ref.extractall('.')
        
        # Find the extracted wikiart folder
        for root, dirs, files in os.walk('.'):
            if 'wikiart' in dirs:
                dataset_path = os.path.join(root, 'wikiart')
                break
        
        print(f"✅ Dataset extracted to: {dataset_path}")
        break

if dataset_path is None:
    print("❌ Error: Could not find wikiart folder in uploaded zip file")
    print("Make sure you zipped the 'wikiart' folder (not its parent directory)")

# Check what we got
if dataset_path and os.path.exists(dataset_path):
    art_styles = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
    print(f"\n🎨 Found {len(art_styles)} art styles:")
    for style in sorted(art_styles):
        count = len([f for f in os.listdir(os.path.join(dataset_path, style)) if f.endswith('.jpg')])
        print(f"  - {style}: {count} images")
    
    total_images = sum(len([f for f in os.listdir(os.path.join(dataset_path, style)) if f.endswith('.jpg')]) 
                      for style in art_styles)
    print(f"\n📊 Total images: {total_images:,}")
else:
    print("❌ Please upload the wikiart dataset zip file")
```

**Cell 3: Configuration**
```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, applications
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_DIR = Path(dataset_path)
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_STAGE1 = 10
EPOCHS_STAGE2 = 20

print(f"Data directory: {DATA_DIR}")
print(f"Image size: {IMAGE_SIZE}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Total epochs: {EPOCHS_STAGE1 + EPOCHS_STAGE2}")
```

**Cell 4: Create Data Generators**
```python
def create_data_generators():
    """Create data generators with augmentation"""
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

# Create generators
train_gen, val_gen = create_data_generators()

# Get class information
num_classes = len(train_gen.class_indices)
class_names = list(train_gen.class_indices.keys())

print(f"\nFound {num_classes} art styles:")
for style, idx in train_gen.class_indices.items():
    print(f"  {idx}: {style}")

print(f"\nTraining samples: {train_gen.samples}")
print(f"Validation samples: {val_gen.samples}")
```

**Cell 5: Build Model**
```python
def build_model(num_classes):
    """Build ResNet50 model with transfer learning"""
    print("Building ResNet50 model with transfer learning...")
    
    # Load pre-trained ResNet50
    base_model = ResNet50(
        include_top=False,
        weights='imagenet',
        input_shape=IMAGE_SIZE + (3,)
    )
    
    # Freeze base model layers
    base_model.trainable = False
    
    # Add custom classification head
    model = tf.keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("Model summary:")
    model.summary()
    
    return model, base_model

# Build model
model, base_model = build_model(num_classes)
```

**Cell 6: Train Model**
```python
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
        'best_model_stage1.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    # Stage 1: Train only the top layers (frozen base)
    print("\n🎯 Stage 1: Training top layers (frozen base)...")
    history1 = model.fit(
        train_gen,
        epochs=EPOCHS_STAGE1,
        validation_data=val_gen,
        callbacks=[early_stopping, reduce_lr, model_checkpoint],
        verbose=1
    )
    
    # Stage 2: Fine-tune the entire model
    print("\n🎯 Stage 2: Fine-tuning entire model...")
    base_model.trainable = True
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model_checkpoint2 = ModelCheckpoint(
        'best_model_stage2.h5',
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

# Train the model
history1, history2 = train_model(model, train_gen, val_gen, base_model)
```

**Cell 7: Evaluate and Save**
```python
# Evaluate model
def evaluate_model(model, val_gen, class_names):
    """Evaluate model performance"""
    print("Evaluating model...")
    
    # Get predictions
    predictions = model.predict(val_gen)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = val_gen.classes
    
    # Classification report
    print("\n📈 Classification Report:")
    print(classification_report(true_classes, predicted_classes, target_names=class_names))
    
    # Confusion matrix
    cm = confusion_matrix(true_classes, predicted_classes)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - Art Style Classification')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()
    
    return predictions

# Evaluate model
predictions = evaluate_model(model, val_gen, class_names)

# Save final model
model.save('art_style_resnet50_final.h5')
print("✅ Final model saved as 'art_style_resnet50_final.h5'")

# Save class names
with open('class_names.txt', 'w') as f:
    for name in class_names:
        f.write(f"{name}\n")
print("✅ Class names saved as 'class_names.txt'")

# Create a zip file for easy download
import zipfile
with zipfile.ZipFile('art_classifier_model.zip', 'w') as zipf:
    zipf.write('art_style_resnet50_final.h5')
    zipf.write('class_names.txt')
    if os.path.exists('best_model_stage1.h5'):
        zipf.write('best_model_stage1.h5')
    if os.path.exists('best_model_stage2.h5'):
        zipf.write('best_model_stage2.h5')

print("✅ All files packaged in 'art_classifier_model.zip'")
print("\n📥 Ready for download!")
print("Files to download:")
print("  - art_classifier_model.zip (contains everything)")
print("  - art_style_resnet50_final.h5 (main model)")
print("  - class_names.txt (art style labels)")
```

### 4. Download Your Model
1. **Wait for training to complete** (1-2 hours)
2. **Download the zip file**: Click on `art_classifier_model.zip` in the file browser (left sidebar)
3. **Extract the files** to your local project folder
4. **Replace the old model** in your `outputs/models/` directory

### 5. Use Your Trained Model
Once you download and extract the files, you can:
- Run `py app.py` to launch the Gradio interface
- Test with real paintings like "Starry Night" by Van Gogh
- Get much better accuracy (85-90% vs 26% with sample data)

## Expected Results
- **Training time**: 1-2 hours (vs 7-8 hours on CPU)
- **Accuracy**: 85-90% on validation set
- **Art styles**: 13 different styles including Impressionism, Expressionism, Baroque, etc.
- **Model size**: ~94MB

## Troubleshooting
- If Colab disconnects, just re-run the cells (data is cached)
- If you run out of disk space, reduce BATCH_SIZE to 16
- If training is slow, make sure GPU is enabled in Runtime settings

Good luck! 🚀
