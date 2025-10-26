"""
Streamlit GUI Application for Sign Language Detection
Provides user-friendly interface with webcam feed and controls
"""

import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pyttsx3
from PIL import Image
import time
import os

# Page configuration
st.set_page_config(
    page_title="Sign Language Detection System",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1E88E5;
        text-align: center;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #424242;
        text-align: center;
        margin-bottom: 2rem;
    }
    .detected-text {
        font-size: 2rem;
        color: #2E7D32;
        font-weight: bold;
        padding: 20px;
        background-color: #E8F5E9;
        border-radius: 10px;
        text-align: center;
        margin: 20px 0;
    }
    .info-box {
        padding: 15px;
        background-color: #E3F2FD;
        border-left: 5px solid #1E88E5;
        border-radius: 5px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

class SignLanguageApp:
    def __init__(self):
        self.model = None
        self.labels = None
        self.mp_hands = mp.solutions.hands
        self.hands = None
        self.mp_draw = mp.solutions.drawing_utils
        self.engine = None
        
    def load_model(self):
        """Load trained model"""
        if os.path.exists('models/sign_language_model.h5'):
            self.model = keras.models.load_model('models/sign_language_model.h5')
            self.labels = np.load('models/label_classes.npy')
            return True
        return False
    
    def initialize_mediapipe(self):
        """Initialize MediaPipe hands"""
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
    
    def initialize_tts(self):
        """Initialize text-to-speech"""
        try:
            self.engine = pyttsx3.init()
            self.engine.setProperty('rate', 150)
            return True
        except:
            return False
    
    def extract_landmarks(self, hand_landmarks):
        """Extract hand landmarks"""
        landmarks = []
        for landmark in hand_landmarks.landmark:
            landmarks.extend([landmark.x, landmark.y, landmark.z])
        return np.array(landmarks).reshape(1, -1)
    
    def predict_sign(self, landmarks):
        """Predict sign from landmarks"""
        prediction = self.model.predict(landmarks, verbose=0)
        confidence = np.max(prediction)
        predicted_class = np.argmax(prediction)
        predicted_label = self.labels[predicted_class]
        return predicted_label, confidence
    
    def speak(self, text):
        """Text to speech"""
        if self.engine:
            try:
                self.engine.say(text)
                self.engine.runAndWait()
            except:
                pass

# Initialize app
if 'app' not in st.session_state:
    st.session_state.app = SignLanguageApp()
    st.session_state.detected_text = ""
    st.session_state.running = False

app = st.session_state.app

# Header
st.markdown('<div class="main-header">🤟 Sign Language Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Real-time ASL Recognition with AI</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    # Model status
    st.subheader("Model Status")
    if app.load_model():
        st.success("✅ Model loaded successfully")
        st.info(f"Classes: {len(app.labels)}")
    else:
        st.error("❌ Model not found. Please train the model first.")
        st.code("python scripts/train_model.py", language="bash")
    
    st.divider()
    
    # Detection settings
    st.subheader("Detection Settings")
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.7, 0.05)
    detection_cooldown = st.slider("Detection Cooldown (s)", 0.5, 5.0, 2.0, 0.5)
    
    st.divider()
    
    # Instructions
    st.subheader("📖 Instructions")
    st.markdown("""
    1. Click **Start Detection**
    2. Show ASL signs to camera
    3. View detected letters
    4. Click **Speak** to hear text
    5. Click **Clear** to reset
    """)
    
    st.divider()
    
    # About
    st.subheader("ℹ️ About")
    st.markdown("""
    This system uses:
    - **MediaPipe** for hand tracking
    - **TensorFlow** for classification
    - **OpenCV** for video processing
    - **pyttsx3** for speech synthesis
    """)

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📹 Camera Feed")
    video_placeholder = st.empty()
    
with col2:
    st.subheader("📝 Detected Text")
    text_placeholder = st.empty()
    
    # Control buttons
    col_btn1, col_btn2, col_btn3 = st.columns(3)
    
    with col_btn1:
        if st.button("▶️ Start", use_container_width=True):
            st.session_state.running = True
            app.initialize_mediapipe()
            app.initialize_tts()
    
    with col_btn2:
        if st.button("⏸️ Stop", use_container_width=True):
            st.session_state.running = False
    
    with col_btn3:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.detected_text = ""
    
    # Speak button
    if st.button("🔊 Speak Text", use_container_width=True):
        if st.session_state.detected_text:
            app.speak(st.session_state.detected_text)
            st.success("Speaking...")
        else:
            st.warning("No text to speak")
    
    # Statistics
    st.divider()
    st.subheader("📊 Statistics")
    stats_placeholder = st.empty()

# Detection loop
if st.session_state.running and app.model is not None:
    cap = cv2.VideoCapture(0)
    last_detection_time = 0
    prediction_history = []
    
    while st.session_state.running:
        success, frame = cap.read()
        if not success:
            st.error("Failed to access camera")
            break
        
        # Flip and process frame
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = app.hands.process(rgb_frame)
        
        current_time = time.time()
        detected_sign = "None"
        confidence = 0.0
        
        # Process hand landmarks
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw landmarks
                app.mp_draw.draw_landmarks(
                    frame, hand_landmarks, app.mp_hands.HAND_CONNECTIONS)
                
                # Predict
                landmarks = app.extract_landmarks(hand_landmarks)
                predicted_label, conf = app.predict_sign(landmarks)
                
                detected_sign = predicted_label
                confidence = conf
                
                # Add to text if confidence is high
                if conf > confidence_threshold:
                    cv2.putText(frame, f"{predicted_label} ({conf*100:.1f}%)", 
                               (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                    
                    # Add to detected text with cooldown
                    if current_time - last_detection_time > detection_cooldown:
                        st.session_state.detected_text += predicted_label
                        last_detection_time = current_time
                else:
                    cv2.putText(frame, "Low Confidence", (10, 50),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
        else:
            cv2.putText(frame, "No hand detected", (10, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # Display frame
        video_placeholder.image(frame, channels="BGR", use_container_width=True)
        
        # Display detected text
        if st.session_state.detected_text:
            text_placeholder.markdown(
                f'<div class="detected-text">{st.session_state.detected_text}</div>',
                unsafe_allow_html=True
            )
        else:
            text_placeholder.info("No text detected yet...")
        
        # Display statistics
        stats_placeholder.markdown(f"""
        <div class="info-box">
        <b>Current Sign:</b> {detected_sign}<br>
        <b>Confidence:</b> {confidence*100:.1f}%<br>
        <b>Text Length:</b> {len(st.session_state.detected_text)} characters
        </div>
        """, unsafe_allow_html=True)
        
        # Small delay
        time.sleep(0.03)
    
    cap.release()

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: #757575; padding: 20px;'>
    <p>Built with ❤️ using Streamlit, TensorFlow, and MediaPipe</p>
    <p>For educational and accessibility purposes</p>
</div>
""", unsafe_allow_html=True)
