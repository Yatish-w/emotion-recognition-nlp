# Classical ML — Emotion Recognition

TF-IDF + OneVsRest classifiers trained on GoEmotions (28-label multi-label classification).

## Files

- `emotion_classical.ipynb` — full pipeline: data loading, label distribution, text-length analysis, preprocessing, model training, class-imbalance handling, threshold tuning, comprehensive evaluation (Micro-F1 / Subset Acc / Hamming Acc / TP/FP/FN/TN), per-class P/R/F1, error analysis

## Models Trained

| Model | File | Notes |
|---|---|---|
| Logistic Regression | `models/logistic_regression.pkl` | No class weights; per-class thresholds (min 0.45) |
| LinearSVC | `models/svm_calibrated.pkl` | `class_weight='balanced'`; Platt-calibrated; per-class thresholds (min 0.30) |
| XGBoost | `models/xgboost.pkl` | Default; threshold 0.30 |
| TF-IDF Vectorizer | `models/tfidf_vectorizer.pkl` | 15k features, bigrams, sublinear TF |
| MultiLabelBinarizer | `models/mlb.pkl` | 28 GoEmotions labels |
| LR Thresholds | `models/thresholds_lr.pkl` | Per-class optimal thresholds |
| SVM Thresholds | `models/thresholds_svm.pkl` | Per-class optimal thresholds |

## Run Notebook

```bash
cd classical_ml
jupyter notebook emotion_classical.ipynb
```

Run all cells in order. Models save to `models/`.
