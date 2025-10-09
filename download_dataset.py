#!/usr/bin/env python3
"""
Download WikiArt dataset from Kaggle
"""

import os
import zipfile
from pathlib import Path
import kaggle

def download_wikiart_dataset():
    """Download WikiArt dataset from Kaggle"""
    
    print("Downloading WikiArt dataset from Kaggle...")
    
    # Set up Kaggle API (you need to have kaggle.json in ~/.kaggle/)
    try:
        kaggle.api.dataset_download_files(
            'cdminix/wikiart', 
            path='.', 
            unzip=True
        )
        print("✅ Dataset downloaded successfully!")
        
        # Check what was downloaded
        current_dir = Path('.')
        for item in current_dir.iterdir():
            if item.is_dir() and 'wikiart' in item.name.lower():
                print(f"📁 Found dataset folder: {item}")
                return str(item)
                
    except Exception as e:
        print(f"❌ Error downloading dataset: {e}")
        print("\n📝 Manual download instructions:")
        print("1. Go to: https://www.kaggle.com/datasets/cdminix/wikiart")
        print("2. Click 'Download' button")
        print("3. Extract the zip file to your project folder")
        print("4. Make sure the folder is named 'wikiart'")
        return None

if __name__ == "__main__":
    dataset_path = download_wikiart_dataset()
    if dataset_path:
        print(f"🎨 Dataset ready at: {dataset_path}")
    else:
        print("⚠️ Please download the dataset manually")
