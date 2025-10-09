# 🎨 WikiArt Dataset Setup Instructions

## Option 1: Manual Download (Recommended)

1. **Go to the dataset page:**
   - Visit: https://www.kaggle.com/datasets/cdminix/wikiart

2. **Download the dataset:**
   - Click the "Download" button
   - You'll get a zip file (around 1-2 GB)

3. **Extract to your project:**
   - Extract the zip file to your project folder
   - Make sure the folder is named `wikiart`
   - The structure should look like:
   ```
   sanatakimitespiti/
   ├── wikiart/
   │   ├── baroque/
   │   │   ├── image1.jpg
   │   │   ├── image2.jpg
   │   │   └── ...
   │   ├── impressionism/
   │   │   ├── image1.jpg
   │   │   └── ...
   │   ├── cubism/
   │   ├── realism/
   │   ├── abstract_art/
   │   └── expressionism/
   ```

## Option 2: Kaggle API (Advanced)

If you want to use the API:

1. **Get Kaggle API key:**
   - Go to: https://www.kaggle.com/account
   - Click "Create New API Token"
   - Download `kaggle.json`

2. **Setup API key:**
   - Create folder: `C:\Users\elife\.kaggle\`
   - Put `kaggle.json` in that folder

3. **Run download script:**
   ```bash
   py download_dataset.py
   ```

## After Download

Once you have the dataset:

1. **Run the training:**
   ```bash
   py train_art_classifier.py
   ```

2. **Test the model:**
   ```bash
   py app.py
   ```

## Expected Results

- **Training time:** 30-60 minutes (depending on your computer)
- **Expected accuracy:** 85-90%
- **Art styles:** 5-6 main styles (Baroque, Impressionism, Cubism, Realism, Abstract, Expressionism)
