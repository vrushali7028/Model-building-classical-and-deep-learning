Speech Emotion Recognition – Model Development
Project Overview

Speech Emotion Recognition (SER) is a machine learning and deep learning-based project that aims to identify human emotions from speech audio by analyzing extracted audio features.

This repository focuses on model development, training, evaluation, and performance comparison using classical machine learning and deep learning algorithms.

My Role and Responsibilities

My contribution to this project includes:

Developing classical machine learning models.
Implementing deep learning models.
Training and testing different models using the extracted feature dataset.
Evaluating model performance.
Comparing the performance of all four models.
Saving trained models for future predictions.
Models Implemented
Classical Machine Learning Models
Support Vector Machine (SVM)
Random Forest Classifier
Deep Learning Models
1D Convolutional Neural Network (1D-CNN)
CNN-LSTM Model
Technologies Used
Python
NumPy
Pandas
Scikit-learn
TensorFlow / Keras
Matplotlib
Seaborn
Joblib
Project Structure
text
Speech-Emotion-Recognition/
│
├── models/
├── trained_models/
├── evaluation/
├── results/
├── train_models.py
├── requirements.txt
└── README.md

Model Evaluation

The models are evaluated using the following performance metrics:

Accuracy
Precision
Recall
F1-Score
Confusion Matrix
Classification Report

The performance of classical machine learning and deep learning models is compared to understand their effectiveness in speech emotion classification.

Dataset

The project uses the RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song) dataset.

The models are trained using the extracted and processed feature dataset.

Installation

Clone the repository:

bash
git clone https://github.com/vrushali7028/Model-building-classical-and-deep-learning.git


Navigate to the project directory:

bash
cd Model-building-classical-and-deep-learning


Install the required libraries:

bash
pip install -r requirements.txt

Run the Project
bash
python train_models.py

Project Objective

The main objective is to develop and compare classical machine learning and deep learning models for speech emotion recognition and identify their performance in classifying different human emotions from speech.

Author

Vrushali Patil

Role: Model Development, Training and Evaluation
