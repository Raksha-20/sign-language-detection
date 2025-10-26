"""
Data Collection Script for Sign Language Detection
Captures hand landmarks using MediaPipe and saves to CSV
"""

import cv2
import mediapipe as mp
import csv
import os
import numpy as np

class DataCollector:
    def __init__(self):
        # Initialize MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # ASL alphabet labels (A-Z)
        self.labels = [chr(i) for i in range(65, 91)]  # A-Z
        self.current_label_idx = 0
        self.samples_per_label = 100
        self.current_sample = 0
        
        # Data storage
        self.data = []
        
        # Create data directory
        os.makedirs('data', exist_ok=True)
        
    def extract_landmarks(self, hand_landmarks):
        """Extract normalized landmark coordinates"""
        landmarks = []
        
        # Get all landmark coordinates
        for landmark in hand_landmarks.landmark:
            landmarks.extend([landmark.x, landmark.y, landmark.z])
        
        return landmarks
    
    def collect_data(self):
        """Main data collection loop"""
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("=" * 60)
        print("SIGN LANGUAGE DATA COLLECTION")
        print("=" * 60)
        print("\nInstructions:")
        print("- Press SPACE to capture sample")
        print("- Press 'n' to move to next letter")
        print("- Press 'q' to quit")
        print("=" * 60)
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                continue
            
            # Flip frame horizontally for mirror view
            frame = cv2.flip(frame, 1)
            
            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            # Current label
            current_label = self.labels[self.current_label_idx]
            
            # Display information
            info_text = f"Letter: {current_label} | Sample: {self.current_sample}/{self.samples_per_label}"
            cv2.putText(frame, info_text, (10, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.putText(frame, "Press SPACE to capture", (10, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Draw hand landmarks
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_draw.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                    
                    # Show ready indicator
                    cv2.putText(frame, "Hand Detected!", (10, 120), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "No hand detected", (10, 120), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Progress bar
            progress = int((self.current_sample / self.samples_per_label) * 400)
            cv2.rectangle(frame, (10, 150), (410, 180), (50, 50, 50), -1)
            cv2.rectangle(frame, (10, 150), (10 + progress, 180), (0, 255, 0), -1)
            
            cv2.imshow('Data Collection', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            # Capture sample
            if key == ord(' '):
                if results.multi_hand_landmarks:
                    landmarks = self.extract_landmarks(results.multi_hand_landmarks[0])
                    self.data.append([current_label] + landmarks)
                    self.current_sample += 1
                    print(f"✓ Captured sample {self.current_sample} for letter {current_label}")
                    
                    # Move to next letter automatically
                    if self.current_sample >= self.samples_per_label:
                        self.current_label_idx += 1
                        self.current_sample = 0
                        
                        if self.current_label_idx >= len(self.labels):
                            print("\n✓ Data collection complete!")
                            self.save_data()
                            break
                        else:
                            print(f"\n→ Moving to letter {self.labels[self.current_label_idx]}")
                else:
                    print("✗ No hand detected! Please show your hand.")
            
            # Next letter
            elif key == ord('n'):
                if self.current_sample > 0:
                    self.current_label_idx += 1
                    self.current_sample = 0
                    
                    if self.current_label_idx >= len(self.labels):
                        print("\n✓ Data collection complete!")
                        self.save_data()
                        break
                    else:
                        print(f"\n→ Skipped to letter {self.labels[self.current_label_idx]}")
            
            # Quit
            elif key == ord('q'):
                if len(self.data) > 0:
                    print("\n⚠ Saving partial data...")
                    self.save_data()
                break
        
        cap.release()
        cv2.destroyAllWindows()
        self.hands.close()
    
    def save_data(self):
        """Save collected data to CSV"""
        if len(self.data) == 0:
            print("No data to save!")
            return
        
        filepath = 'data/landmarks.csv'
        
        # Create header
        header = ['label']
        for i in range(21):  # 21 landmarks
            header.extend([f'x{i}', f'y{i}', f'z{i}'])
        
        # Write to CSV
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(self.data)
        
        print(f"\n✓ Data saved to {filepath}")
        print(f"✓ Total samples: {len(self.data)}")

if __name__ == "__main__":
    collector = DataCollector()
    collector.collect_data()
