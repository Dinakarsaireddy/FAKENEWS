# Fake News Detection Project

This project detects whether a given news article is real or fake using machine learning. It processes text, extracts features, trains a classification model, and predicts the authenticity of news content.

## Features
- Text preprocessing (cleaning, stopword removal, tokenization)
- TF-IDF / Word Embedding based feature extraction
- Machine learning model for classification
- Real/Fake news prediction for new inputs

## Tech Stack
- Python
- Scikit-learn
- Pandas, NumPy
- NLTK / SpaCy
- Flask (optional UI)

## How to Run
pip install -r requirements.txt
python main.py


## Project Structure
/fakenews
├── main.py
├── model.pkl
├── dataset.csv
├── requirements.txt
└── README.md


## Output
The model predicts whether the input news is:
- **FAKE**
- **REAL**

## Author
Dinakar Reddy
