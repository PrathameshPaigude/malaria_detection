# Malaria Detection using Deep Learning

## Overview
This project uses Deep Learning (CNN with MobileNetV2 transfer learning)
to detect malaria parasites from microscopic blood cell images.

## Features
- CNN-based malaria detection
- Transfer learning using MobileNetV2
- Flask web application
- Image upload and prediction
- Confidence score output

## Technologies Used
- Python
- TensorFlow / Keras
- Flask
- NumPy
- Matplotlib
- Scikit-learn

## Dataset
NIH Malaria Cell Images Dataset

Contains 27,000+ microscopic images:
- Parasitized
- Uninfected

## Model Accuracy
~92–95% validation accuracy

## How to Run

Install dependencies:

pip install -r requirements.txt

Train model:

python train_model.py

Run web app:

python app.py

Open browser:

http://127.0.0.1:5000