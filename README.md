Diabetic Retinopathy Detection using Deep Learning

## Repository

🔗 GitHub: https://github.com/Vallareee/dr-detection


## Overview

An end-to-end deep learning system for detecting the severity of Diabetic Retinopathy from retinal images using a CNN (MobileNetV2), a Flask backend API, and a web-based frontend for real-time predictions.

## Key Features

- End-to-end deep learning pipeline for medical image classification
- Transfer learning using MobileNetV2
- Class imbalance handling with weighted loss
- Flask-based REST API for model inference
- Web interface for real-time prediction
- Visual evaluation using confusion matrix and classification report



This project is an end-to-end deep learning application for detecting the severity of Diabetic Retinopathy (DR) from retinal fundus images.

The system uses a transfer learning–based CNN model, a Flask backend API, and a simple web frontend that allows users to upload a retinal image and receive a prediction instantly.

Note: This project is for educational and demonstration purposes only and should not be used for real medical diagnosis.

### Problem Statement:
Diabetic Retinopathy is a diabetes-related eye disease that can lead to vision loss if not detected early. Manual screening is time-consuming and requires trained medical professionals. This project demonstrates how deep learning can assist in automated DR severity classification.

### Dataset:
The dataset consists of retinal images categorized into five classes:
- no_DR
- mild
- moderate
- severe
- proliferate_DR

The dataset is structured in folders and loaded using Keras utilities. Due to size and licensing constraints, the full dataset is not included in this repository.

## Model Architecture

- Base Model: MobileNetV2 (pre-trained on ImageNet)
- Input size: 224 × 224 RGB images
- Custom classification head:
  - Global Average Pooling
  - Dropout (to reduce overfitting)
  - Dense layer with softmax activation (5 output classes)

### Training Strategy
- Transfer learning with frozen base layers during initial training
- Fine-tuning of deeper convolutional layers with a lower learning rate
- Data augmentation to improve generalization
- Class weighting to address dataset imbalance

## Web Application Demo

![Web Application Prediction](screenshots/frontend_prediction.png)

## Model Evaluation

### Confusion Matrix

![Confusion Matrix](screenshots/confusion_matrix.png)


### Classification Report

![Classification Report](screenshots/classification_report.png)

## How Prediction Works

1. The uploaded retinal image is resized to 224×224 pixels.
2. Pixel values are normalized to the range [0, 1].
3. The image is passed through the trained CNN model.
4. Softmax probabilities are computed for each class.
5. The class with the highest probability is returned along with confidence.

## Results Summary

- The model performs best on the **no_DR** class due to higher data availability.
- Some confusion exists between **moderate** and **severe** stages, which is expected due to visual similarity.
- Overall performance demonstrates the effectiveness of transfer learning on limited medical datasets.

## Project Structure

dr-detection/
├── src/              # Training, evaluation, backend code
├── frontend/         # HTML, CSS, JavaScript frontend
├── models/           # Trained model and outputs
├── data/             # Dataset (not included)
├── requirements.txt
├── README.md

### Evaluation:
The model is evaluated using accuracy, precision, recall, F1-score, and confusion matrix visualization.

### Application Architecture:
Retinal Image → Preprocessing → CNN Model → Flask API → Web Frontend

### How to Run:
1. Clone the repository
2. Create and activate a virtual environment
3. Install dependencies from requirements.txt
4. Run the Flask backend
5. Open the frontend HTML file and upload an image

### Technologies Used:
- Python
- TensorFlow / Keras
- NumPy, Pandas
- Scikit-learn
- Flask
- HTML, CSS, JavaScript
- Matplotlib, Seaborn

## Limitations

- The model is trained on a limited dataset and may not generalize to all retinal images.
- Some confusion exists between adjacent severity classes due to visual similarity.
- This project is intended for educational purposes only.

## Author

**Vallaree Saikhedkar**  
B.Tech – Computer Science & Design  

This project was developed as part of academic learning and portfolio development in machine learning and computer vision.


