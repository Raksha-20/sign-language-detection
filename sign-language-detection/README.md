# Sign Language Detection System

## 🎯 Project Overview

### Aim
To develop a real-time sign language detection system that can recognize hand gestures from American Sign Language (ASL) and convert them into text and speech, enabling better communication for the hearing-impaired community.

### Objectives
1. Capture hand gestures in real-time using webcam
2. Preprocess hand landmarks using MediaPipe
3. Train a CNN model to classify ASL signs (A-Z)
4. Convert recognized signs to text and speech
5. Provide an intuitive GUI for easy interaction

### Applications
- **Education**: Teaching ASL to students
- **Communication**: Real-time translation for hearing-impaired individuals
- **Accessibility**: Making digital content more accessible
- **Healthcare**: Patient-doctor communication
- **Customer Service**: Inclusive service experiences

## 🏗️ System Architecture

\`\`\`
┌─────────────┐
│   Webcam    │
│   Input     │
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│   MediaPipe     │
│ Hand Detection  │
│  & Landmarks    │
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│ Preprocessing   │
│ Normalization   │
│ Feature Extract │
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│   CNN Model     │
│  Classification │
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│  Text Output    │
│  Speech Output  │
└─────────────────┘
\`\`\`

## 📦 Installation

### Prerequisites
- Python 3.8 or higher
- Webcam
- 4GB RAM minimum

### Install Dependencies

\`\`\`bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install required packages
pip install opencv-python==4.8.1.78
pip install mediapipe==0.10.8
pip install tensorflow==2.15.0
pip install numpy==1.24.3
pip install pandas==2.1.4
pip install matplotlib==3.8.2
pip install scikit-learn==1.3.2
pip install pyttsx3==2.90
pip install streamlit==1.29.0
pip install Pillow==10.1.0
\`\`\`

## 🚀 Quick Start

### 1. Collect Training Data
\`\`\`bash
python scripts/collect_data.py
\`\`\`

### 2. Train the Model
\`\`\`bash
python scripts/train_model.py
\`\`\`

### 3. Run Real-time Detection
\`\`\`bash
python scripts/realtime_detection.py
\`\`\`

### 4. Launch GUI Application
\`\`\`bash
streamlit run app.py
\`\`\`

## 📊 Dataset

The system uses hand landmark data extracted from ASL gestures:
- **Classes**: 26 (A-Z alphabet signs)
- **Features**: 63 (21 landmarks × 3 coordinates)
- **Samples per class**: 100+ recommended
- **Data format**: Normalized x, y, z coordinates

## 🧠 Model Architecture

\`\`\`
Input Layer (63 features)
    ↓
Dense Layer (128 units, ReLU)
    ↓
Dropout (0.3)
    ↓
Dense Layer (64 units, ReLU)
    ↓
Dropout (0.3)
    ↓
Dense Layer (32 units, ReLU)
    ↓
Output Layer (26 units, Softmax)
\`\`\`

## 📈 Performance Metrics

Expected performance after training:
- **Training Accuracy**: 95-98%
- **Validation Accuracy**: 90-95%
- **Real-time FPS**: 20-30 FPS
- **Inference Time**: ~30-50ms per frame

## 🎓 Project Structure

\`\`\`
sign-language-detection/
├── app.py                      # Streamlit GUI application
├── scripts/
│   ├── collect_data.py         # Data collection script
│   ├── train_model.py          # Model training script
│   └── realtime_detection.py   # Real-time detection script
├── models/
│   └── sign_language_model.h5  # Trained model (generated)
├── data/
│   └── landmarks.csv           # Training data (generated)
├── docs/
│   ├── REPORT.md              # Detailed project report
│   └── PRESENTATION.md        # PowerPoint content
└── README.md                   # This file
\`\`\`

## 🔮 Future Enhancements

1. **Expanded Vocabulary**: Add support for words and phrases
2. **Multi-language Support**: Include other sign languages (BSL, ISL)
3. **Sentence Formation**: Context-aware word prediction
4. **Mobile Application**: Deploy on Android/iOS
5. **Cloud Integration**: Real-time translation service
6. **Gesture Smoothing**: Temporal models (LSTM/GRU)
7. **Two-hand Detection**: Support for complex signs
8. **Custom Training**: User-specific gesture learning

## 📝 License

MIT License - Feel free to use for educational and commercial purposes.

## 👥 Contributors

Built with ❤️ for accessibility and inclusion.
