# -----------------------------
# Age and Emotion Detection GUI (Windows-friendly)
# -----------------------------

import os
import streamlit as st
import librosa
import numpy as np
import tensorflow as tf

# Load your trained model (replace with your actual model path)
model = tf.keras.models.load_model("model.h5")

# ---- Pitch-based male voice check ----
def is_male_voice(audio_path):
    signal, sr = librosa.load(audio_path, sr=22050)
    pitches, magnitudes = librosa.piptrack(y=signal, sr=sr)
    pitch_values = pitches[pitches > 0]

    if len(pitch_values) == 0:
        return False  # No pitch detected

    avg_pitch = np.mean(pitch_values)

    if avg_pitch < 200:  # Slightly higher threshold
        return True
    else:
        return False

# ---- Audio feature extraction ----
def extract_features(audio_path):
    signal, sr = librosa.load(audio_path, sr=22050)
    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=50)
    mfcc = np.mean(mfcc.T, axis=0)
    mfcc = mfcc.reshape(1, -1)  # reshape for model input
    return mfcc

# ---- Emotion label mapping (same as training) ----
emotion_map = {
    0: "neutral",
    1: "calm",
    2: "happy",
    3: "sad",
    4: "angry",
    5: "fearful",
    6: "disgust",
    7: "surprised"
}

# ---- Streamlit GUI ----
st.title("Age and Emotion Detection System")
st.write("Upload a male speech audio file (.wav) to analyze age and emotion.")

uploaded_file = st.file_uploader("Upload Audio File (.wav only)", type=["wav"])

if uploaded_file is not None:
    # Save uploaded file temporarily in a safe folder
    temp_dir = "temp_audio"
    os.makedirs(temp_dir, exist_ok=True)
    audio_path = os.path.join(temp_dir, uploaded_file.name)

    with open(audio_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Play uploaded audio
    st.audio(audio_path)

    # Check if male voice
    if not is_male_voice(audio_path):
        st.error("Please upload a male voice for analysis")
        st.stop()

    # Extract features for prediction
    features = extract_features(audio_path)

    # Predict age and emotion
    prediction = model.predict(features)
    
    # Model outputs: [age_pred, emotion_pred]
    # If your model predicts age and emotion separately, adjust accordingly
    if len(prediction) == 2:
        age_pred, emotion_pred = prediction
        predicted_emotion = np.argmax(emotion_pred)
    else:
        age_pred = prediction[0][0]
        predicted_emotion = np.argmax(prediction[0][1:])  # if concatenated output

    predicted_emotion_label = emotion_map.get(predicted_emotion, "unknown")

    # Post-processing: check senior citizen logic
    if age_pred >= 60:
        st.warning("Senior Citizen Detected")
        st.write(f"Predicted Age: {int(age_pred)}")
        st.write(f"Predicted Emotion: {predicted_emotion_label}")
    else:
        st.write(f"Predicted Age: {int(age_pred)}")
        st.info("Emotion detection skipped for age < 60")
