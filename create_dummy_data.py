#!/usr/bin/env python3
"""
Create dummy data for testing the model
"""

import os
import numpy as np
from PIL import Image
from pathlib import Path

# Create dummy data structure
data_dir = Path('wikiart')
data_dir.mkdir(exist_ok=True)

# Create dummy classes
classes = ['baroque', 'impressionism', 'cubism', 'realism', 'abstract_art']

for class_name in classes:
    class_dir = data_dir / class_name
    class_dir.mkdir(exist_ok=True)
    
    # Create 20 dummy images per class
    for i in range(20):
        # Create random colorful image
        img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        img.save(class_dir / f'dummy_{i:03d}.jpg')
    
    print(f"Created {class_name} with 20 dummy images")

print("Dummy data created successfully!")
print("You can replace these with real WikiArt images later.")

