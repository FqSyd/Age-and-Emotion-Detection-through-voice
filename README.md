# Age and Emotion Detection Using Speech Signals

This project focuses on detecting human emotion (and basic demographic attributes) from speech audio using machine learning and deep learning techniques. The system extracts audio features from speech files and uses a trained neural network model to perform predictions.

---

## Project Overview

Speech carries strong emotional and behavioral cues. By analyzing these signals, this system can identify emotional states such as happiness, sadness, anger, fear, and more. The project also demonstrates how audio-based machine learning models can be connected to a simple graphical user interface.

---

## Datasets Used

- **Mozilla Common Voice**
  - Used for general speech samples
  - Limited demographic metadata, so placeholders are used where needed

- **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)**
  - Used for emotion classification
  - Emotion labels extracted directly from file naming conventions

---

## Feature Extraction

- Audio files are processed using the **Librosa** library
- **MFCC (Mel-Frequency Cepstral Coefficients)** are extracted
- Mean MFCC values are used as input features for the model

---

## Model Architecture

- 1D Convolutional Neural Network (CNN)
- Convolution + pooling layers for feature learning
- Dense layers for classification
- Optimized using Adam optimizer

---

## Graphical User Interface

A simple GUI is developed using **Streamlit** that allows users to:
- Upload a `.wav` audio file
- Listen to the uploaded audio
- View the predicted emotion output in real time

---

## How to Run the Project

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
