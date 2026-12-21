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

**CS6120 NLP — Northeastern University**

Multi-label emotion classification on the [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) dataset (28 emotion labels, 54,263 Reddit comments). We compare three families of models — Classical ML, custom Deep Learning, and fine-tuned Transformers — and deploy all eight in a live Gradio app with a Mood Journal feature.

**[▶ Live demo on Hugging Face](https://huggingface.co/spaces/YatishW79/emotion-recognition-nlp)** · Python · scikit-learn · XGBoost · PyTorch · Hugging Face Transformers · Gradio

![Macro- and micro-F1 across seven transformer experiment rounds](transformers/results/experiment_progression.png)
*Seven experiment rounds (epochs, learning rate, class-weight caps, per-class thresholds) took RoBERTa's macro-F1 from 0.38 to 0.53.*

> The Space sleeps when idle; the first load takes about a minute.

---

## Models & Results (Test Set)

| Model | Type | Micro F1 | Macro F1 | Hamming Loss |
|---|---|---|---|---|
| Logistic Regression | Classical ML | 0.4448 | 0.2388 | 0.0342 |
| LinearSVC | Classical ML | 0.5233 | 0.4266 | 0.0458 |
| XGBoost | Classical ML | 0.5485 | 0.4044 | 0.0378 |
| BiLSTM | Deep Learning | 0.5415 | 0.4548 | 0.0469 |
| CNN-LSTM | Deep Learning | 0.5371 | 0.4428 | 0.0457 |
| DistilBERT | Transformer | 0.5665 | 0.5197 | — |
| BERT | Transformer | 0.5663 | 0.5065 | — |
| RoBERTa | Transformer | **0.5678** | **0.5252** | — |

All classical models use TF-IDF (15k features, bigrams) + OneVsRestClassifier with per-class threshold tuning on the validation set.  
Classical ML by Yatish · Deep Learning (BiLSTM, CNN-LSTM, Transformers) by Surender ([donutglaze](https://huggingface.co/donutglaze))

---

## Project Structure

```
emotion-recognition-nlp/
├── app/
│   ├── app.py                      # Gradio app (main entry point)
│   ├── lstm_model.py               # BiLSTMClassifier and CNNLSTMClassifier definitions
│   ├── requirements.txt
│   └── models/
│       ├── classical/              # TF-IDF vectorizer, classifiers, thresholds (.pkl)
│       ├── lstm/                   # BiLSTM weights + vocab (.pt, .pkl)
│       └── cnn_lstm/               # CNN-LSTM weights + vocab (.pt, .pkl)
├── classical_ml/
│   ├── emotion_classical.ipynb     # Classical ML training + evaluation (Yatish)
│   ├── models/                     # Saved PKL files
│   └── charts/                     # Evaluation figures
├── deep_learning/
│   ├── lstm_training.ipynb         # BiLSTM training (Surender)
│   └── cnn_lstm_training.ipynb     # CNN-LSTM training (Surender)
├── transformers/                   # BERT / DistilBERT / RoBERTa fine-tuning, experiments, results
├── report/                         # LaTeX project report + figures
├── requirements.txt                # Root requirements (HF Spaces)
└── README.md
```

---

## Run Locally

```bash
git clone https://github.com/Yatish-w/emotion-recognition-nlp.git
cd emotion-recognition-nlp
pip install -r app/requirements.txt
python app/app.py
```

Open http://localhost:7860 in your browser.

> **Note:** Transformer models (RoBERTa, DistilBERT, BERT) download automatically from HuggingFace Hub on first use (~300 MB each). Classical ML and custom DL models are bundled in the repo under `app/models/`.
