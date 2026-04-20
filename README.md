---
title: Emotion Recognition NLP
emoji: 😀
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.23.3
app_file: app/app.py
pinned: false
---

# Emotion Recognition in Text

CS6120 NLP Project — Northeastern University  
Multi-label emotion classification on the [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) dataset (28 labels).

**Live demo:** https://huggingface.co/spaces/YatishW79/emotion-recognition-nlp

---

## Project Structure

```
emotion-recognition-nlp/
├── app/
│   ├── app.py                  # Gradio app (main entry point)
│   ├── requirements.txt        # Python dependencies
│   └── classical_models/       # Trained classical ML model files
│       ├── tfidf_vectorizer.pkl
│       ├── mlb.pkl
│       ├── logistic_regression_balanced.pkl
│       ├── svm_calibrated.pkl
│       ├── xgboost.pkl
│       ├── thresholds_lr.pkl
│       └── thresholds_svm.pkl
├── classical_ml/
│   ├── emotion_classical.ipynb # Classical ML training notebook (Yatish)
│   └── retrain_lr.py           # Script to retrain Logistic Regression
├── deep_learning/              # DL training notebooks (Surender)
├── requirements.txt            # Root requirements (used by HF Spaces)
└── README.md
```

---

## Models

| Model | Type | Micro F1 | Macro F1 |
|---|---|---|---|
| Logistic Regression | Classical ML | 0.4448 | 0.2388 |
| LinearSVC | Classical ML | 0.5384 | 0.3755 |
| XGBoost | Classical ML | 0.5485 | 0.4044 |
| DistilBERT | Deep Learning | 0.5665 | 0.5197 |
| BERT | Deep Learning | 0.5663 | 0.5065 |
| RoBERTa | Deep Learning | 0.5678 | 0.5252 |

Classical ML by Yatish · Deep Learning by Surender ([donutglaze](https://huggingface.co/donutglaze))

---

## Run Locally

```bash
git clone https://github.khoury.northeastern.edu/yatish/emotion-recognition-nlp.git
cd emotion-recognition-nlp
pip install -r app/requirements.txt
python app/app.py
```

Then open http://localhost:7860 in your browser.

> **Note:** Deep Learning models (RoBERTa, DistilBERT, BERT) download automatically from HuggingFace Hub on first use (~300MB each). Classical ML models are included in the repo under `app/classical_models/`.
