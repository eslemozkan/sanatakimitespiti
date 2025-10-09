#!/usr/bin/env python3
"""
Create sample art dataset for testing
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

def create_sample_art_dataset():
    """Create a small sample dataset for testing"""
    
    print("Creating sample art dataset for testing...")
    
    # Create dataset directory
    data_dir = Path('wikiart')
    data_dir.mkdir(exist_ok=True)
    
    # Define art styles and their characteristics
    styles = {
        'baroque': {'colors': [(139, 69, 19), (160, 82, 45), (205, 133, 63)], 'style': 'dark, dramatic'},
        'impressionism': {'colors': [(255, 215, 0), (255, 165, 0), (255, 69, 0)], 'style': 'bright, light'},
        'cubism': {'colors': [(128, 0, 128), (75, 0, 130), (138, 43, 226)], 'style': 'geometric, abstract'},
        'realism': {'colors': [(105, 105, 105), (128, 128, 128), (169, 169, 169)], 'style': 'natural, detailed'},
        'abstract_art': {'colors': [(255, 0, 0), (0, 255, 0), (0, 0, 255)], 'style': 'colorful, non-representational'}
    }
    
    # Create images for each style
    for style_name, style_info in styles.items():
        style_dir = data_dir / style_name
        style_dir.mkdir(exist_ok=True)
        
        print(f"Creating {style_name} images...")
        
        # Create 30 images per style
        for i in range(30):
            # Create a 224x224 image
            img = Image.new('RGB', (224, 224), color=(255, 255, 255))
            draw = ImageDraw.Draw(img)
            
            # Add style-specific elements
            if style_name == 'baroque':
                # Dark, dramatic style
                for _ in range(20):
                    x1, y1 = np.random.randint(0, 224, 2)
                    x2, y2 = x1 + np.random.randint(10, 50), y1 + np.random.randint(10, 50)
                    color = style_info['colors'][np.random.randint(0, len(style_info['colors']))]
                    draw.rectangle([x1, y1, x2, y2], fill=color, outline=(0, 0, 0))
                    
            elif style_name == 'impressionism':
                # Bright, light style with brush strokes
                for _ in range(50):
                    x, y = np.random.randint(0, 224, 2)
                    color = style_info['colors'][np.random.randint(0, len(style_info['colors']))]
                    draw.ellipse([x-5, y-5, x+5, y+5], fill=color)
                    
            elif style_name == 'cubism':
                # Geometric, abstract style
                for _ in range(15):
                    points = []
                    for _ in range(3):
                        points.append((np.random.randint(0, 224), np.random.randint(0, 224)))
                    color = style_info['colors'][np.random.randint(0, len(style_info['colors']))]
                    draw.polygon(points, fill=color, outline=(0, 0, 0))
                    
            elif style_name == 'realism':
                # Natural, detailed style
                for _ in range(30):
                    x, y = np.random.randint(0, 224, 2)
                    color = style_info['colors'][np.random.randint(0, len(style_info['colors']))]
                    draw.ellipse([x-3, y-3, x+3, y+3], fill=color)
                    
            elif style_name == 'abstract_art':
                # Colorful, non-representational
                for _ in range(40):
                    x1, y1 = np.random.randint(0, 224, 2)
                    x2, y2 = x1 + np.random.randint(5, 30), y1 + np.random.randint(5, 30)
                    color = style_info['colors'][np.random.randint(0, len(style_info['colors']))]
                    draw.rectangle([x1, y1, x2, y2], fill=color)
            
            # Save image
            img.save(style_dir / f'{style_name}_{i:03d}.jpg')
    
    print(f"Sample dataset created with {len(styles)} styles and 30 images each")
    print("This is for testing purposes. For real results, use the actual WikiArt dataset.")
    
    return True

if __name__ == "__main__":
    create_sample_art_dataset()
