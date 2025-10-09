#!/usr/bin/env python3
"""
Alternative method to get WikiArt dataset
"""

import os
import requests
import zipfile
from pathlib import Path
import urllib.request

def download_wikiart_alternative():
    """Try to download WikiArt dataset using alternative methods"""
    
    print("🎨 Attempting to download WikiArt dataset...")
    
    # Check if we already have the dataset
    if Path('wikiart').exists():
        print("✅ WikiArt dataset already exists!")
        return True
    
    print("📥 Dataset not found. Please download manually:")
    print("\n🔗 Download from: https://www.kaggle.com/datasets/cdminix/wikiart")
    print("📁 Extract to: wikiart/ folder in your project")
    print("\n📋 Expected structure:")
    print("wikiart/")
    print("├── baroque/")
    print("├── impressionism/")
    print("├── cubism/")
    print("├── realism/")
    print("├── abstract_art/")
    print("└── expressionism/")
    
    return False

if __name__ == "__main__":
    download_wikiart_alternative()
