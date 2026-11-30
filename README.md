Explainable AI Framework for Deepfake Voice Detection in Digital Forensics

📌 Project Overview

The Explainable AI Framework for Deepfake Voice Detection in Digital Forensics is an AI-powered system designed to identify whether an audio recording contains genuine human speech or artificially generated (deepfake) speech.

With the rapid development of AI-based voice cloning and speech synthesis technologies, distinguishing authentic audio from manipulated audio has become increasingly challenging.

This project combines Deep Learning and Explainable Artificial Intelligence (XAI) to detect manipulated speech and provide interpretable insights into the model's predictions.

The system uses a CNN-BiLSTM architecture to extract relevant audio features and learn temporal patterns, while Explainable AI techniques help users understand why an audio recording is classified as real or fake.

🎯 Objectives

- Detect AI-generated and manipulated speech accurately.
- Extract meaningful audio features using MFCC and Mel Spectrograms.
- Develop a hybrid CNN-BiLSTM deep learning model.
- Improve prediction transparency using Explainable AI techniques.
- Identify important audio segments that influence model predictions.
- Provide a user-friendly web interface for audio analysis.
- Support digital forensic investigations through interpretable detection results.

🛠️ Technologies Used

Category| Technologies
Programming Language| Python
Deep Learning| PyTorch
Deep Learning Architecture| CNN + BiLSTM
Audio Processing| MFCC, Mel Spectrogram
Explainable AI| Grad-CAM, Attention Mechanism
Generative AI| Google Gemini API
Backend| Flask
Frontend| HTML, CSS, JavaScript
Dataset| UASpeech
Deployment| Render
Version Control| Git and GitHub

🧠 System Architecture

The project follows a multi-stage audio analysis pipeline.

1. Audio Input: The user uploads an audio recording through the web application.
2. Preprocessing: The uploaded audio is processed and converted into suitable numerical representations.
3. Feature Extraction: MFCC and Mel Spectrogram features are extracted to capture important speech characteristics.
4. Deep Learning Classification: The CNN extracts local acoustic patterns, while the BiLSTM learns temporal relationships in the audio features.
5. Attention Mechanism: Important portions of the audio sequence receive greater attention during classification.
6. Prediction: The model classifies the recording as Real or Fake.
7. Explainability: Grad-CAM and attention-based visualizations highlight relevant audio regions.
8. AI Explanation: Gemini is used to generate human-readable explanations based on the detection results and available interpretability information.

🔬 Model Architecture

CNN-BiLSTM Hybrid Model

The proposed model combines Convolutional Neural Networks (CNN) and Bidirectional Long Short-Term Memory (BiLSTM) networks.

1. Convolutional Neural Network (CNN)

- Extracts local acoustic features from audio representations.
- Identifies relevant speech patterns and frequency variations.
- Learns distinguishing characteristics between genuine and manipulated speech.

2. Bidirectional Long Short-Term Memory (BiLSTM)

- Captures temporal dependencies in speech.
- Processes sequential information in both forward and backward directions.
- Helps identify inconsistencies in speech patterns.

3. Attention Mechanism

- Focuses on important time steps in the audio sequence.
- Helps identify regions that contribute significantly to classification.
- Supports the interpretation of model predictions.

4. Classification Layer

The final classification layer predicts one of two classes:

- "Real (0)" – Genuine human speech.
- "Fake (1)" – AI-generated or manipulated speech.

🔍 Explainable AI (XAI)

A major contribution of this project is the integration of Explainable AI techniques to improve model transparency.

Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) helps visualize the regions of the input representation that influence the model's prediction.

Attention Visualization

The attention mechanism identifies important temporal segments within the audio sequence, helping users understand which portions contributed to the final prediction.

Gemini-Based Explanation

Google Gemini is integrated to generate understandable explanations from the model's prediction and explainability outputs.

This helps bridge the gap between complex deep learning predictions and human understanding.

📊 Model Performance

The trained model achieved approximately 98% classification accuracy during evaluation.

Confusion Matrix

Actual / Predicted| Real (0)| Fake (1)
Real (0)| 347| 2
Fake (1)| 1| 318

Evaluation Results

- True Positives (Fake): 318
- True Negatives (Real): 347
- False Positives: 2
- False Negatives: 1
- Classification Threshold: 0.563

The results demonstrate strong classification performance on the evaluated dataset.

Note: These results represent the project's evaluation dataset and should not be interpreted as a guarantee of performance on every unseen deepfake audio source.

🌐 Web Application

The project includes a Flask-based web application that allows users to interact with the trained model.

Key Features

- Upload audio recordings for analysis.
- Detect genuine and AI-generated speech.
- Display classification results.
- Show confidence scores.
- Visualize important audio regions.
- Provide explainable AI insights.
- Generate human-readable explanations using Gemini.

🚀 Installation and Setup

Prerequisites

- Python 3.10
- pip
- Git

1. Clone the Repository

git clone https://github.com/SibiyonS/Major_Project.git

2. Navigate to the Project Directory

cd Major_Project

3. Create a Virtual Environment

python -m venv venv

Activate the environment:

Windows:

venv\Scripts\activate

Linux / macOS:

source venv/bin/activate

4. Install Dependencies

pip install -r requirements.txt

5. Configure Environment Variables

Configure the required API credentials, including the Google Gemini API key, if using the AI explanation feature.

Keep API keys in environment variables and never upload credentials to GitHub.

6. Run the Application

python app.py

Open the application in your browser at:

http://127.0.0.1:5000

Ensure that the trained model weights and other required project files are available before running the application.

📁 Dataset

The project uses the UASpeech dataset for speech-related model development and evaluation.

Audio data is transformed into MFCC and Mel Spectrogram representations before being passed to the deep learning model.

The dataset is used to support model training and evaluation. Refer to the dataset's official licensing and usage conditions before redistribution.

🔮 Future Enhancements

- Improve detection performance on unseen and real-world deepfake audio.
- Expand training using additional publicly available deepfake speech datasets.
- Explore transformer-based audio detection architectures.
- Improve model generalization across different recording environments.
- Optimize inference speed using model quantization and efficient batching.
- Enhance explainability through more detailed audio-segment analysis.
- Develop a more comprehensive digital forensic reporting system.

👨‍💻 Project Team

Project Title: Explainable AI Framework for Deepfake Voice Detection in Digital Forensics

Institution: SASTRA Deemed University

Department: Computer Science and Engineering

Academic Year: 2025–2026

Team Members:

- Lokeshwaran M
- Parthasarathy P
- Sibiyon S

📌 Conclusion

This project demonstrates how Deep Learning and Explainable AI can be combined to address the growing challenge of deepfake voice detection.

By integrating CNN-BiLSTM classification, audio feature extraction, attention mechanisms, Grad-CAM visualization, and Gemini-based explanations, the proposed framework aims to provide not only accurate predictions but also meaningful insights into the decision-making process.

The system contributes towards building more transparent and interpretable AI-based audio forensic solutions.

---

Developed as an Academic Major Project | SASTRA Deemed University | 2025–2026