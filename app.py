import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import resnet50
import gradio as gr

# Settings must match training
IMAGE_SIZE = (224, 224)
MODEL_DIR = Path('outputs/models')
MODEL_PATH = MODEL_DIR / 'art_style_resnet50.h5'
CLASS_NAMES_PATH = MODEL_DIR / 'class_names.json'

# Try to load model and classes
if not MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists():
	msg = (
		"Model or class names not found. Please train via ArtStyleClassification.ipynb first.\n"
		f"Expected: {MODEL_PATH} and {CLASS_NAMES_PATH}"
	)
	raise SystemExit(msg)

model = keras.models.load_model(MODEL_PATH)
with open(CLASS_NAMES_PATH, 'r', encoding='utf-8') as f:
	class_names = json.load(f)


def predict_image(img: np.ndarray):
	# img is HxWxC uint8 from gradio
	img_resized = tf.image.resize(img, IMAGE_SIZE)
	img_batched = tf.expand_dims(img_resized, axis=0)
	img_pre = resnet50.preprocess_input(tf.cast(img_batched, tf.float32))
	probs = model.predict(img_pre, verbose=0)[0]
	top_idx = int(np.argmax(probs))
	top_class = class_names[top_idx]
	confidence = float(probs[top_idx])
	return {cls: float(probs[i]) for i, cls in enumerate(class_names)}, f"{top_class} (%{confidence*100:.1f})"

label = gr.Label(num_top_classes=min(5, len(class_names)))

demo = gr.Interface(
	fn=predict_image,
	inputs=gr.Image(type='numpy'),
	outputs=[label, gr.Textbox(label='Tahmin')],
	title='Sanat Akımı Tespiti',
	description='Bir tablo görseli yükleyin; model sanat akımını tahmin etsin.'
)

if __name__ == '__main__':
	demo.launch()

