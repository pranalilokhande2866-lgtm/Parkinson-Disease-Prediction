# 🧠 Parkinson's Disease Prediction

An interactive machine learning application that predicts Parkinson's disease patterns using voice measurements and a trained Support Vector Machine (SVM) model.

## 📌 Project Overview

This project uses machine learning to classify voice measurements into two categories:

- Class 0: Healthy class
- Class 1: Parkinson's disease class

The application allows users to enter 22 voice measurements manually instead of relying on predefined values.

## 🚀 Features

- Interactive Streamlit web interface
- User-provided numerical inputs
- Input validation and missing-field detection
- SVM-based classification
- Two-column input layout
- User-friendly prediction results
- Educational medical disclaimer

## 🛠️ Technologies Used

- Python
- Streamlit
- NumPy
- Scikit-learn
- Support Vector Machine (SVM)
- Pickle

## 📊 Input Features

The model uses 22 voice measurements grouped into:

- Voice pitch
- Pitch variation (Jitter)
- Loudness variation (Shimmer)
- Voice noise measurements
- Voice complexity measurements

## 📂 Project Structure

```text
Parkinson-Disease-Prediction/
├── app.py
├── deploy_SVM.pkl
├── requirements.txt
├── .gitignore
├── README.md
└── ParkinsonDisease.ipynb
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Parkinson-Disease-Prediction.git
```

### 2. Navigate to the project directory

```bash
cd Parkinson-Disease-Prediction
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

### 5. Open the application

Visit http://localhost:8501 in your browser.

## 🔄 Application Workflow

1. Enter the 22 voice measurements.
2. Validate the required input values.
3. Pass the input to the trained SVM model.
4. Display the predicted classification.

## ⚠️ Disclaimer

This project is developed for educational and research purposes only. It is not a medical diagnostic tool and must not be used as a substitute for professional medical advice.

## 🔮 Future Improvements

- Automatic voice feature extraction
- Voice recording upload
- Model performance visualization
- Deployment as a publicly accessible web application