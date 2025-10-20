"""
🎧 Deepfake Audio Detector — Web App (Deployable Version)
Author: Victor 😎
Description:
Upload an audio file and detect whether it's a human or AI-generated voice
using a pre-trained CNN model.
"""

import streamlit as st
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras.models import load_model
import io
import matplotlib.pyplot as plt

# ----------------------------
# Load pre-trained model
# ----------------------------
@st.cache_resource
def load_cnn_model():
    model = load_model("Pro model.keras")
    return model

# ----------------------------
# Convert Audio -> Mel Spectrogram
# ----------------------------
def audio_to_spectrogram(file_bytes):
    try:
        y, sr = librosa.load(io.BytesIO(file_bytes.read()), sr=None)
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        S_DB = librosa.power_to_db(S, ref=np.max)
        S_DB = np.resize(S_DB, (128, 128))
        S_DB = (S_DB - S_DB.min()) / (S_DB.max() - S_DB.min())
        return S_DB
    except Exception as e:
        st.warning(f"⚠️ Error processing file: {e}")
        return np.zeros((128, 128))

# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="🎧 Deepfake Audio Detector", layout="centered")
st.title("🎧 Deepfake Audio Detector")
st.markdown("This app uses a trained CNN model to detect **AI-generated voices** vs **Human voices**.")

# Load model
try:
    model = load_cnn_model()
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"❌ Failed to load model: {e}")
    st.stop()

# Upload audio
uploaded_file = st.file_uploader("🎵 Upload an audio file", type=["wav", "mp3", "flac", "ogg", "m4a"])

if uploaded_file:
    st.audio(uploaded_file, format='audio/wav')
    
    with st.spinner("Processing audio..."):
        spec = audio_to_spectrogram(uploaded_file)
        spec_img = spec  # for display
        spec = spec[np.newaxis, ..., np.newaxis]

    # Display mel spectrogram
    fig, ax = plt.subplots()
    ax.imshow(spec_img, aspect='auto', origin='lower')
    ax.set_title("Mel-Spectrogram")
    ax.axis("off")
    st.pyplot(fig)

    # Predict
    with st.spinner("Analyzing voice..."):
        pred = model.predict(spec)[0][0]

    # Display result
    if pred < 0.5:
        st.success(f"✅ Prediction: **HUMAN** (confidence: {(1-pred)*100:.2f}%)")
    else:
        st.error(f"🤖 Prediction: **AI-GENERATED** (confidence: {pred*100:.2f}%)")
else:
    st.info("👆 Upload a file to start detection.")
