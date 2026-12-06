# Real-Time Sign Language Translator Using Video Prediction

An AI-powered web application that recognizes sign language gestures from webcam or uploaded video and converts them into readable text and speech.

## Project Overview

This project uses Python, Flask, MediaPipe, and Long Short-Term Memory (LSTM) networks to recognize sign language gestures from video input.

MediaPipe extracts hand landmark coordinates from video frames. The extracted landmark sequences are processed by a trained LSTM model to predict the corresponding sign language sentence.

## Technologies Used

- Python
- Flask
- TensorFlow / Keras
- MediaPipe
- OpenCV
- NumPy
- HTML, CSS, JavaScript
- Text-to-Speech

## Key Features

- Real-time sign recognition using a webcam
- Video upload and gesture prediction
- Hand landmark extraction using MediaPipe
- LSTM-based sequence classification
- Text prediction output
- Text-to-Speech functionality
- Dataset collection and preprocessing support

## System Architecture

1. Webcam or uploaded video input
2. Video preprocessing and frame sampling
3. Hand landmark extraction using MediaPipe
4. Sequence normalization
5. Trained LSTM model
6. Sign language prediction
7. Text output and speech output

## Project Structure

```text
signlang-recovered/
│
├── app.py
├── app_speak_routes.py
├── requirements.txt
├── dataset/
├── model/
│   ├── sign_model.keras
│   └── labels.pkl
├── static/
│   ├── css/
│   ├── js/
│   ├── images/
│   ├── audio/
│   └── uploads/
├── templates/
└── utils/
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Mohanashankare/signlang-recovered.git
```

### 2. Open the project folder

```bash
cd signlang-recovered
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python app.py
```

Open the local Flask address displayed in your terminal.

## Machine Learning Model

The project uses an LSTM model trained on sequences of hand landmark coordinates extracted using MediaPipe.

- Input: Sequential hand landmark features
- Model: LSTM
- Output: Predicted sign language class

## Future Enhancements

- Expand the sign language dataset
- Improve prediction accuracy
- Support continuous sentence recognition
- Add more sign language vocabulary
- Improve model evaluation using precision, recall, and F1-score

## Author

**Mohanashankare VK**

GitHub: https://github.com/Mohanashankare

---

**Project:** Real-Time Sign Language Translator Using Video Prediction