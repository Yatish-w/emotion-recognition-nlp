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

CS6120 NLP Project - Northeastern University

Detects emotions from the GoEmotions dataset taxonomy (28 labels, multi-label classification).

## Models
- **Logistic Regression** - TF-IDF + OneVsRest (Classical ML)
- **LinearSVC** - TF-IDF + OneVsRest (Classical ML)
- **XGBoost** - TF-IDF + OneVsRest (Classical ML)
- **BiLSTM** - PyTorch (Deep Learning)
- **DistilBERT** - Fine-tuned HuggingFace transformer
- **RoBERTa** - Fine-tuned HuggingFace transformer
