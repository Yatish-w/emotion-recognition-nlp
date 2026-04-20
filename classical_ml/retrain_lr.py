"""
Retrain Logistic Regression WITHOUT class_weight='balanced'.
Tunes thresholds with hard minimum of 0.45.
Saves: models/logistic_regression.pkl
       models/logistic_regression_balanced.pkl  (overwrites — app.py loads this name)
       models/thresholds_lr.pkl
"""
import os, re, warnings
import numpy as np
import joblib
from datasets import load_dataset
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, hamming_loss

warnings.filterwarnings("ignore")
os.makedirs("models", exist_ok=True)

# ── 1. Load data ──────────────────────────────────────────────────────────────
print("Loading GoEmotions...")
dataset = load_dataset("go_emotions", "simplified")
EMOTION_LABELS = dataset["train"].features["labels"].feature.names
print(f"Labels ({len(EMOTION_LABELS)}): {EMOTION_LABELS}")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def build_split(split):
    return [clean_text(t) for t in split["text"]], split["labels"]

train_texts, train_labels = build_split(dataset["train"])
val_texts,   val_labels   = build_split(dataset["validation"])
test_texts,  test_labels  = build_split(dataset["test"])
print(f"Split sizes — train: {len(train_texts)}, val: {len(val_texts)}, test: {len(test_texts)}")

# ── 2. Load existing TF-IDF & MLB (already fitted) ───────────────────────────
print("\nLoading existing tfidf_vectorizer.pkl and mlb.pkl...")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")
mlb   = joblib.load("models/mlb.pkl")

y_train = mlb.transform(train_labels)
y_val   = mlb.transform(val_labels)
y_test  = mlb.transform(test_labels)

X_train = tfidf.transform(train_texts)
X_val   = tfidf.transform(val_texts)
X_test  = tfidf.transform(test_texts)
print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")

# ── 3. Retrain LR WITHOUT class_weight='balanced' ────────────────────────────
print("\nTraining Logistic Regression (no class_weight)...")
lr = OneVsRestClassifier(
    LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs"),
    n_jobs=-1,
)
lr.fit(X_train, y_train)
print("Training done.")

# ── 4. Evaluate on test set ──────────────────────────────────────────────────
y_pred_default = (lr.predict_proba(X_test) >= 0.5).astype(int)
micro = f1_score(y_test, y_pred_default, average="micro", zero_division=0)
macro = f1_score(y_test, y_pred_default, average="macro", zero_division=0)
hl    = hamming_loss(y_test, y_pred_default)
print(f"\n[Default 0.5 threshold] Micro F1: {micro:.4f}  Macro F1: {macro:.4f}  Hamming: {hl:.4f}")

# ── 5. Tune per-class thresholds (min 0.45) ───────────────────────────────────
print("\nTuning per-class thresholds on validation set (min 0.45)...")
MIN_THRESHOLD = 0.45
proba_val = lr.predict_proba(X_val)
n_classes = proba_val.shape[1]
best_thresholds = np.full(n_classes, 0.5)

for cls in range(n_classes):
    best_f1, best_t = 0.0, 0.5
    for t in np.arange(0.10, 0.91, 0.05):
        y_pred_cls = (proba_val[:, cls] >= t).astype(int)
        f1 = f1_score(y_val[:, cls], y_pred_cls, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    best_thresholds[cls] = max(best_t, MIN_THRESHOLD)  # hard floor

print("Optimal thresholds per emotion (LR, min=0.45):")
for label, t in zip(EMOTION_LABELS, best_thresholds):
    print(f"  {label:<20}  {t:.2f}")

# ── 6. Re-evaluate with tuned thresholds ─────────────────────────────────────
proba_test = lr.predict_proba(X_test)
y_pred_tuned = (proba_test >= best_thresholds[np.newaxis, :]).astype(int)
micro_t = f1_score(y_test, y_pred_tuned, average="micro", zero_division=0)
macro_t = f1_score(y_test, y_pred_tuned, average="macro", zero_division=0)
hl_t    = hamming_loss(y_test, y_pred_tuned)
print(f"\n[Tuned thresholds]      Micro F1: {micro_t:.4f}  Macro F1: {macro_t:.4f}  Hamming: {hl_t:.4f}")

# ── 7. Save models ────────────────────────────────────────────────────────────
joblib.dump(lr,               "models/logistic_regression.pkl")
joblib.dump(lr,               "models/logistic_regression_balanced.pkl")  # app.py loads this name
joblib.dump(best_thresholds,  "models/thresholds_lr.pkl")
print("\nSaved:")
print("  models/logistic_regression.pkl")
print("  models/logistic_regression_balanced.pkl  (overwritten — used by app.py)")
print("  models/thresholds_lr.pkl")

# ── 8. Sanity check ───────────────────────────────────────────────────────────
sanity = "I'm so frustrated with this situation, nothing ever works out."
x_s    = tfidf.transform([clean_text(sanity)])
proba_s = lr.predict_proba(x_s)[0]
ratio_s = proba_s / np.maximum(best_thresholds, 1e-6)
# sigmoid normalization (same as app.py)
scores_s = 1.0 / (1.0 + np.exp(-(ratio_s - 1.0)))

print(f'\nSanity check: "{sanity}"')
top = sorted(zip(EMOTION_LABELS, scores_s), key=lambda x: x[1], reverse=True)[:8]
for label, score in top:
    flag = " ← ACTIVE" if score >= 0.5 else ""
    print(f"  {label:<20}  {score:.3f}{flag}")
