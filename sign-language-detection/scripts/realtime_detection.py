"""
Real-time Sign Language Detection Script
Detects hand gestures and converts to text and speech
"""

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pyttsx3
import time

class SignLanguageDetector:
    def __init__(self, model_path='models/sign_language_model.h5'):
        # Load model
        print("Loading model...")
        self.model = keras.models.load_model(model_path)
        self.labels = np.load('models/label_classes.npy')
        print(f"✓ Model loaded with {len(self.labels)} classes")
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Initialize text-to-speech
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 150)
        
        # Detection parameters
        self.prediction_history = []
        self.history_size = 10
        self.confidence_threshold = 0.7
        
        # Text output
        self.detected_text = ""
        self.last_detection_time = 0
        self.detection_cooldown = 2.0  # seconds
        
    def extract_landmarks(self, hand_landmarks):
        """Extract normalized landmark coordinates"""
        landmarks = []
        for landmark in hand_landmarks.landmark:
            landmarks.extend([landmark.x, landmark.y, landmark.z])
        return np.array(landmarks).reshape(1, -1)
    
    def get_stable_prediction(self, prediction):
        """Get stable prediction using history"""
        self.prediction_history.append(prediction)
        
        if len(self.prediction_history) > self.history_size:
            self.prediction_history.pop(0)
        
        # Get most common prediction
        if len(self.prediction_history) >= 5:
            predictions = [p for p in self.prediction_history]
            most_common = max(set(predictions), key=predictions.count)
            return most_common
        
        return prediction
    
    def speak_text(self, text):
        """Convert text to speech"""
        try:
            self.engine.say(text)
            self.engine.runAndWait()
        except:
            pass
    
    def detect(self):
        """Main detection loop"""
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("\n" + "=" * 60)
        print("REAL-TIME SIGN LANGUAGE DETECTION")
        print("=" * 60)
        print("Controls:")
        print("- Press 's' to speak detected text")
        print("- Press 'c' to clear text")
        print("- Press 'q' to quit")
        print("=" * 60 + "\n")
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                continue
            
            # Flip frame
            frame = cv2.flip(frame, 1)
            
            # Convert to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            # Create info panel
            info_panel = np.zeros((200, frame.shape[1], 3), dtype=np.uint8)
            
            current_time = time.time()
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw landmarks
                    self.mp_draw.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                    
                    # Extract features
                    landmarks = self.extract_landmarks(hand_landmarks)
                    
                    # Predict
                    prediction = self.model.predict(landmarks, verbose=0)
                    confidence = np.max(prediction)
                    predicted_class = np.argmax(prediction)
                    predicted_label = self.labels[predicted_class]
                    
                    # Get stable prediction
                    stable_label = self.get_stable_prediction(predicted_label)
                    
                    # Display prediction
                    if confidence > self.confidence_threshold:
                        # Show prediction on frame
                        cv2.putText(frame, f"Sign: {stable_label}", (10, 50),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                        cv2.putText(frame, f"Confidence: {confidence*100:.1f}%", (10, 100),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                        
                        # Add to text if cooldown passed
                        if current_time - self.last_detection_time > self.detection_cooldown:
                            self.detected_text += stable_label
                            self.last_detection_time = current_time
                            print(f"Detected: {stable_label} (Confidence: {confidence*100:.1f}%)")
                    else:
                        cv2.putText(frame, "Low Confidence", (10, 50),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
            else:
                cv2.putText(frame, "No hand detected", (10, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                self.prediction_history.clear()
            
            # Display detected text on info panel
            cv2.putText(info_panel, "Detected Text:", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(info_panel, self.detected_text, (10, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
            
            cv2.putText(info_panel, "Press 's' to speak | 'c' to clear | 'q' to quit", (10, 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            
            # Combine frame and info panel
            combined = np.vstack([frame, info_panel])
            
            cv2.imshow('Sign Language Detection', combined)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('s'):
                if self.detected_text:
                    print(f"Speaking: {self.detected_text}")
                    self.speak_text(self.detected_text)
            elif key == ord('c'):
                self.detected_text = ""
                print("Text cleared")
            elif key == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        self.hands.close()
        self.engine.stop()

if __name__ == "__main__":
    detector = SignLanguageDetector()
    detector.detect()
