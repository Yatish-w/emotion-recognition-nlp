import os
import re
import sys
import pickle
import numpy as np
import joblib
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -- Emotion labels (GoEmotions simplified, 28 classes) -----------------------
EMOTION_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]

FALLBACK_THRESHOLD  = 0.30  # XGBoost cutoff
LR_MIN_THRESHOLD    = 0.40  # hard floor for LR per-class thresholds
MIN_TUNED_THRESHOLD = 0.30  # floor for SVM per-class tuned thresholds

# -- Text cleaning - must match training preprocessing exactly -----------------
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ===============================================================================
# CLASSICAL ML - model loading & prediction
# ===============================================================================

_classical_cache = {}

def _load_classical():
    """Lazy-load classical ML artefacts once, then cache."""
    if _classical_cache:
        return _classical_cache
    _dir = os.path.dirname(__file__)
    base = os.path.join(_dir, "classical_models") if os.path.isdir(os.path.join(_dir, "classical_models")) else _dir
    _classical_cache["tfidf"]          = joblib.load(os.path.join(base, "tfidf_vectorizer.pkl"))
    _classical_cache["mlb"]            = joblib.load(os.path.join(base, "mlb.pkl"))
    # Upgraded models: balanced class weights + calibrated probabilities
    _classical_cache["lr"]             = joblib.load(os.path.join(base, "logistic_regression.pkl"))
    _classical_cache["svm"]            = joblib.load(os.path.join(base, "linearsvc.pkl"))
    _classical_cache["xgb"]            = joblib.load(os.path.join(base, "xgboost.pkl"))
    # Per-class tuned thresholds (LR and SVM only)
    _classical_cache["thresholds_lr"]  = np.maximum(joblib.load(os.path.join(base, "thresholds_lr.pkl")),       LR_MIN_THRESHOLD)
    _classical_cache["thresholds_svm"] = np.maximum(joblib.load(os.path.join(base, "thresholds_linearsvc.pkl")), MIN_TUNED_THRESHOLD)
    return _classical_cache


def predict_classical(text: str, model_key: str) -> np.ndarray:
    """
    Returns a probability array of shape (28,) using the best available model:
    - LR:  balanced class weights + per-class tuned thresholds
    - SVM: balanced + Platt-calibrated probabilities + per-class tuned thresholds
    - XGB: balanced scale_pos_weight (no threshold tuning - uses FALLBACK_THRESHOLD)
    """
    cache = _load_classical()
    X     = cache["tfidf"].transform([clean_text(text)])

    if model_key == "lr":
        proba      = cache["lr"].predict_proba(X)[0]          # (28,)
        thresholds = cache["thresholds_lr"]
        # Sigmoid normalization: sigmoid(ratio - 1) maps scores to (0, 1).
        # ratio >= 1.0 (i.e. proba >= threshold) -> display score > 0.5.
        # Avoids the raw clip-to-1.0 problem that made everything show as 100%.
        ratio  = proba / np.maximum(thresholds, 1e-6)
        scores = 1.0 / (1.0 + np.exp(-(ratio - 1.0)))
    elif model_key == "svm":
        proba      = cache["svm"].predict_proba(X)[0]         # (28,) - calibrated
        thresholds = cache["thresholds_svm"]
        scores = proba / np.maximum(thresholds, 1e-6)
    elif model_key == "xgb":
        scores = cache["xgb"].predict_proba(X)[0]             # (28,)
    else:
        raise ValueError(f"Unknown classical model key: {model_key}")

    return scores.astype(float)


# ===============================================================================
# DEEP LEARNING - Surender's fine-tuned transformers (loaded from HF Hub)
# ===============================================================================

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# LSTM model class lives next to app.py
sys.path.insert(0, os.path.dirname(__file__))
from lstm_model import BiLSTMClassifier  # noqa: E402

_dl_cache = {}

# HF Hub repo IDs for each DL model
_DL_REPOS = {
    "roberta":    "donutglaze/emotion-e6-roberta",
    "distilbert": "donutglaze/emotion-e7-distilbert",
    "bert":       "donutglaze/emotion-e7-bert",
}

def _load_dl(key: str):
    """Lazy-load tokenizer + model from HF Hub, cache after first load."""
    if key not in _dl_cache:
        repo = _DL_REPOS[key]
        tok   = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForSequenceClassification.from_pretrained(repo)
        model.eval()
        _dl_cache[key] = (tok, model)
    return _dl_cache[key]


def _predict_transformer(text: str, key: str) -> np.ndarray:
    """Shared inference logic for all transformer models."""
    tok, model = _load_dl(key)
    inputs = tok(text, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits.squeeze(0)
    # Model outputs 28 values in GoEmotions label order - matches EMOTION_LABELS directly
    return torch.sigmoid(logits).numpy().astype(float)


def predict_roberta(text: str)    -> np.ndarray: return _predict_transformer(text, "roberta")
def predict_distilbert(text: str) -> np.ndarray: return _predict_transformer(text, "distilbert")
def predict_bert(text: str)       -> np.ndarray: return _predict_transformer(text, "bert")


# ===============================================================================
# LSTM - locally trained BiLSTM (run deep_learning/train_lstm.py first)
# ===============================================================================

_lstm_cache: dict = {}
_LSTM_MAX_LEN = 128
_LSTM_THRESHOLD = 0.40


def _load_lstm():
    """Lazy-load BiLSTM model + vocab + thresholds from app/lstm_model/."""
    if _lstm_cache:
        return _lstm_cache["model"], _lstm_cache["vocab"], _lstm_cache["thresholds"]
    model_dir  = os.path.join(os.path.dirname(__file__), "lstm_model")
    ckpt_path  = os.path.join(model_dir, "lstm_model.pt")
    vocab_path = os.path.join(model_dir, "vocab.pkl")
    thr_path   = os.path.join(model_dir, "thresholds_lstm.pkl")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"LSTM checkpoint not found at {ckpt_path}. "
            "Train the model first by running deep_learning/lstm_training.ipynb"
        )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = BiLSTMClassifier(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
    thresholds = joblib.load(thr_path) if os.path.isfile(thr_path) else np.full(28, _LSTM_THRESHOLD)
    _lstm_cache["model"]      = model
    _lstm_cache["vocab"]      = vocab
    _lstm_cache["thresholds"] = thresholds
    return model, vocab, thresholds


def _encode_text(text, vocab, max_len=128):
    tokens = clean_text(text).split()
    unk, pad = vocab.get("<unk>", 1), vocab.get("<pad>", 0)
    ids = [vocab.get(tok, unk) for tok in tokens[:max_len]]
    ids += [pad] * (max_len - len(ids))
    return torch.tensor([ids], dtype=torch.long)


def _ratio_scores(probs, thresholds):
    ratio = probs / np.maximum(thresholds, 1e-6)
    return (1.0 / (1.0 + np.exp(-(ratio - 1.0)))).astype(float)


def predict_lstm(text: str) -> np.ndarray:
    model, vocab, thresholds = _load_lstm()
    with torch.no_grad():
        logits = model(_encode_text(text, vocab)).squeeze(0)
    return _ratio_scores(torch.sigmoid(logits).numpy().astype(float), thresholds)


# ===============================================================================
# CNN-LSTM - locally trained (run deep_learning/cnn_lstm_training.ipynb first)
# ===============================================================================

from lstm_model import CNNLSTMClassifier  # noqa: E402

_cnn_lstm_cache: dict = {}


def _load_cnn_lstm():
    """Lazy-load CNN-LSTM model + vocab + thresholds from app/cnn_lstm_model/."""
    if _cnn_lstm_cache:
        return _cnn_lstm_cache["model"], _cnn_lstm_cache["vocab"], _cnn_lstm_cache["thresholds"]
    model_dir  = os.path.join(os.path.dirname(__file__), "cnn_lstm_model")
    ckpt_path  = os.path.join(model_dir, "cnn_lstm_model.pt")
    vocab_path = os.path.join(model_dir, "vocab.pkl")
    thr_path   = os.path.join(model_dir, "thresholds_cnn_lstm.pkl")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"CNN-LSTM checkpoint not found at {ckpt_path}. "
            "Train the model first by running deep_learning/cnn_lstm_training.ipynb"
        )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = CNNLSTMClassifier(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)
    thresholds = joblib.load(thr_path) if os.path.isfile(thr_path) else np.full(28, 0.40)
    _cnn_lstm_cache["model"]      = model
    _cnn_lstm_cache["vocab"]      = vocab
    _cnn_lstm_cache["thresholds"] = thresholds
    return model, vocab, thresholds


def predict_cnn_lstm(text: str) -> np.ndarray:
    model, vocab, thresholds = _load_cnn_lstm()
    with torch.no_grad():
        logits = model(_encode_text(text, vocab)).squeeze(0)
    return _ratio_scores(torch.sigmoid(logits).numpy().astype(float), thresholds)


# ===============================================================================
# UNIFIED PREDICT - called by Gradio
# ===============================================================================

MODEL_OPTIONS = [
    "Logistic Regression",
    "LinearSVC",
    "XGBoost",
    "BiLSTM",
    "CNN-LSTM",
    "DistilBERT",
    "BERT",
    "RoBERTa",
]

# Per-model prediction threshold (DL models use fixed thresholds from training)
_DL_THRESHOLD = {
    "RoBERTa":    0.80,
    "DistilBERT": 0.70,
    "BERT":       0.75,
    "BiLSTM":     _LSTM_THRESHOLD,
    "CNN-LSTM":   _LSTM_THRESHOLD,
}

_MODEL_FN = {
    "Logistic Regression": lambda t: predict_classical(t, "lr"),
    "LinearSVC":           lambda t: predict_classical(t, "svm"),
    "XGBoost":             lambda t: predict_classical(t, "xgb"),
    "BiLSTM":              predict_lstm,
    "CNN-LSTM":            predict_cnn_lstm,
    "DistilBERT":          predict_distilbert,
    "BERT":                predict_bert,
    "RoBERTa":             predict_roberta,
}


def predict(text: str, model_name: str):
    if not text.strip():
        return {}, ""

    try:
        scores = _MODEL_FN[model_name](text)
    except NotImplementedError as e:
        return {}, f"[!] {e}"
    except FileNotFoundError as e:
        return {}, f"[!] Model files not found: {e}"

    label_scores = {EMOTION_LABELS[i]: float(np.clip(scores[i], 0.0, 1.0)) for i in range(len(EMOTION_LABELS))}

    if model_name in ("Logistic Regression", "LinearSVC", "BiLSTM", "CNN-LSTM"):
        cutoff = 0.5
    elif model_name in _DL_THRESHOLD:
        cutoff = _DL_THRESHOLD[model_name]
    else:
        cutoff = FALLBACK_THRESHOLD

    detected = sorted([k for k, v in label_scores.items() if v >= cutoff], key=lambda k: label_scores[k], reverse=True)
    if not detected:
        detected = sorted(label_scores, key=lambda k: label_scores[k], reverse=True)[:3]

    all_scores = dict(sorted(label_scores.items(), key=lambda x: x[1], reverse=True))
    predicted_str = ", ".join(f"**{k}**" for k in detected)
    return all_scores, f"Detected: {predicted_str}"


# ===============================================================================
# ANALYSIS DATA
# ===============================================================================

# Results on GoEmotions test set (5,427 samples)
# BiLSTM metrics are filled in after training (run deep_learning/train_lstm.py)
RESULTS = [
    # model                micro_f1  macro_f1  hamming
    ("Logistic Regression", 0.4448,   0.2388,   0.0342),
    ("LinearSVC",           0.5384,   0.3755,   0.0359),
    ("XGBoost",             0.5485,   0.4044,   0.0378),
    ("BiLSTM",              0.5415,   0.4548,   0.0469),
    ("CNN-LSTM",            0.5371,   0.4428,   0.0457),
    ("DistilBERT",          0.5665,   0.5197,   0.0392),
    ("BERT",                0.5663,   0.5065,   0.0375),
    ("RoBERTa",             0.5678,   0.5252,   0.0367),
]

def _fmt(v):
    return f"{v:.4f}" if v is not None else "—"

def _row(m, mi, ma, h):
    is_classical = m in ("Logistic Regression", "LinearSVC", "XGBoost")
    model_type   = "Classical ML" if is_classical else "Deep Learning"
    known = [r for r in RESULTS if r[1] is not None]
    best_micro = max(r[1] for r in known) if known else None
    best_macro = max(r[2] for r in known) if known else None
    mi_str = (f"**{_fmt(mi)}**" if mi == best_micro else _fmt(mi)) if mi is not None else "—"
    ma_str = (f"**{_fmt(ma)}**" if ma == best_macro else _fmt(ma)) if ma is not None else "—"
    h_str  = _fmt(h) if h is not None else "—"
    return f"| {m} | {model_type} | {mi_str} | {ma_str} | {h_str} |"

METRICS_MD = "| Model | Type | Micro F1 | Macro F1 | Hamming Loss |\n|---|---|---|---|---|\n" + \
    "\n".join(_row(*r) for r in RESULTS)

# Path to the per-emotion F1 chart generated by the classical_ml notebook
_CHART_PATH = os.path.join(os.path.dirname(__file__), "classical_models", "per_emotion_f1_comparison.png")

# ===============================================================================
# MOOD JOURNAL
# ===============================================================================

_POSITIVE_EMOTIONS = {
    "admiration", "amusement", "approval", "caring", "desire",
    "excitement", "gratitude", "joy", "love", "optimism", "pride", "relief",
}
_NEGATIVE_EMOTIONS = {
    "anger", "annoyance", "disappointment", "disapproval", "disgust",
    "embarrassment", "fear", "grief", "nervousness", "remorse", "sadness",
}

_JOURNAL_PALETTE = [
    "#22c55e", "#eab308", "#6366f1", "#dc2626", "#f97316",
    "#0ea5e9", "#7c3aed", "#ec4899",
]


def _top3_emotions(entry: dict) -> list[str]:
    return sorted(entry, key=lambda k: entry[k], reverse=True)[:3]


def _build_journal_plot(entries: list):
    from collections import Counter
    # Collect all top-3 emotions across entries, ranked by total appearances
    counter = Counter(e for entry in entries for e in _top3_emotions(entry))
    plot_emotions = [em for em, _ in counter.most_common(8)]

    fig, ax = plt.subplots(figsize=(8, 4))
    xs = list(range(1, len(entries) + 1))

    for idx, emotion in enumerate(plot_emotions):
        ys = [e.get(emotion, 0.0) for e in entries]
        ax.plot(xs, ys, marker="o", linewidth=2, markersize=5,
                label=emotion.capitalize(), color=_JOURNAL_PALETTE[idx % len(_JOURNAL_PALETTE)])

    ax.set_xlim(0.5, max(7, len(entries)) + 0.5)
    ax.set_ylim(0, 1)
    ax.set_xticks(range(1, len(entries) + 1))
    ax.set_xlabel("Entry #", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Mood Trends Across Journal Entries", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8, ncol=2, framealpha=0.7)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def _wellness_message(entries: list) -> str:
    if len(entries) == 0:
        return "_Log your first entry to see your wellness summary._"
    if len(entries) < 3:
        return f"_Keep going - {3 - len(entries)} more {'entry' if len(entries)==2 else 'entries'} needed for trend analysis._"

    recent = entries[-3:]

    # -- Average score per emotion across all entries -------------------------
    avgs = {em: float(np.mean([e.get(em, 0.0) for e in entries])) for em in EMOTION_LABELS}
    top3 = sorted(avgs.items(), key=lambda x: x[1], reverse=True)[:3]

    # -- Trend: positive vs negative score, first half vs second half ---------
    def pos_score(e): return max((e.get(em, 0.0) for em in _POSITIVE_EMOTIONS), default=0.0)
    def neg_score(e): return max((e.get(em, 0.0) for em in _NEGATIVE_EMOTIONS), default=0.0)

    mid        = len(entries) // 2
    pos_early  = float(np.mean([pos_score(e) for e in entries[:mid]]))
    pos_late   = float(np.mean([pos_score(e) for e in entries[mid:]]))
    neg_early  = float(np.mean([neg_score(e) for e in entries[:mid]]))
    neg_late   = float(np.mean([neg_score(e) for e in entries[mid:]]))

    if pos_late - pos_early > 0.05:
        trend = "📈 **Trend: Improving** - positive emotions are rising across your entries."
    elif neg_late - neg_early > 0.05:
        trend = "📉 **Trend: Declining** - negative emotions have been increasing recently."
    else:
        trend = "➡️ **Trend: Stable** - your mood has been fairly consistent."

    # -- Wellness alert -------------------------------------------------------
    recent_neg = {em: float(np.mean([e.get(em, 0.0) for e in recent])) for em in _NEGATIVE_EMOTIONS}
    recent_pos = float(np.mean([pos_score(e) for e in recent]))
    dominant_neg = max(recent_neg, key=recent_neg.get)

    if any(v > 0.35 for v in recent_neg.values()):
        alert = f"[!] Your recent entries suggest low mood (elevated **{dominant_neg}**). Consider talking to someone you trust."
    elif recent_pos > 0.4:
        alert = "😊 Your recent entries show a positive mood. Keep it up!"
    else:
        alert = "🙂 Your mood appears balanced in recent entries."

    dominant = "  |  ".join(f"**{e.capitalize()}** ({s:.0%})" for e, s in top3)

    return (
        f"### Mood Summary ({len(entries)} entries)\n\n"
        f"{trend}\n\n"
        f"{alert}\n\n"
        f"**Top emotions across all entries:**\n{dominant}"
    )


def log_journal_entry(text: str, entries: list):
    if not text.strip():
        fig = _build_journal_plot(entries) if entries else None
        return entries, fig, _wellness_message(entries), "✏️ Write something before logging.", text

    scores    = predict_roberta(text)
    entry     = {EMOTION_LABELS[i]: float(scores[i]) for i in range(len(EMOTION_LABELS))}

    was_full  = len(entries) >= 7
    entries   = (entries + [entry])[-7:]

    fig    = _build_journal_plot(entries)
    msg    = _wellness_message(entries)
    status = "Journal full - oldest entry replaced." if was_full else f"Entry {len(entries)}/7 logged."
    return entries, fig, msg, status, ""


# ===============================================================================
# GRADIO UI
# ===============================================================================

EXAMPLES = [
    ["I finally passed my exam after months of hard work, I can't believe it!", "Logistic Regression"],
    ["I'm so frustrated with this situation, nothing ever works out.", "LinearSVC"],
    ["I can't believe they would do something like that, it's absolutely disgusting.", "XGBoost"],
    ["Seeing my family after so long made me cry tears of joy.", "BiLSTM"],
    ["I'm nervous about tomorrow's presentation but I think I've prepared enough.", "CNN-LSTM"],
    ["This is so funny I can't stop laughing, my sides hurt!", "DistilBERT"],
    ["I'm really scared about what might happen next, I feel so helpless.", "BERT"],
    ["Thank you so much for everything, I truly appreciate your kindness and support.", "RoBERTa"],
]

_theme = gr.themes.Soft().set(
    button_primary_background_fill="#ea580c",
    button_primary_background_fill_hover="#c2410c",
    button_primary_text_color="#ffffff",
)

with gr.Blocks(title="Emotion Recognition in Text", theme=_theme) as demo:
    gr.Markdown("# Emotion Recognition in Text")

    with gr.Tabs():

        # -- Tab 1: Predict ----------------------------------------------------
        with gr.Tab("Predict"):
            with gr.Row():
                with gr.Column(scale=3):
                    text_input = gr.Textbox(
                        label="Input Text",
                        placeholder="Type or paste any text here...",
                        lines=4,
                    )
                    with gr.Row():
                        model_dropdown = gr.Dropdown(
                            choices=MODEL_OPTIONS,
                            value="LinearSVC",
                            label="Model",
                            scale=2,
                        )
                        submit_btn = gr.Button("Predict", variant="primary", scale=1)
                    status_output = gr.Markdown()

                with gr.Column(scale=2):
                    label_output = gr.Label(
                        label="Emotion Scores (all 28 emotions)",
                        num_top_classes=28,
                    )

            submit_btn.click(
                fn=predict,
                inputs=[text_input, model_dropdown],
                outputs=[label_output, status_output],
            )
            text_input.submit(
                fn=predict,
                inputs=[text_input, model_dropdown],
                outputs=[label_output, status_output],
            )

            gr.Examples(
                examples=EXAMPLES,
                inputs=[text_input, model_dropdown],
                outputs=[label_output, status_output],
                fn=predict,
                cache_examples=False,
                label="Try these examples",
            )

        # -- Tab 2: Model Analysis ---------------------------------------------
        with gr.Tab("Model Analysis"):
            gr.Markdown("## Test Set Performance - GoEmotions (5,427 samples)")
            gr.Markdown(METRICS_MD)
            gr.Markdown(
                """
                ### Key Findings
                - **RoBERTa** achieves the best overall performance (Micro F1: 0.5678, Macro F1: 0.5252); all three transformers cluster within 0.002 Micro F1 of each other, suggesting marginal returns from larger models on this task
                - **XGBoost** is the strongest classical model (Micro F1: 0.5485) and comes surprisingly close to transformers on frequency-weighted prediction — the gap only widens on Macro F1 (0.4044 vs ~0.52), where rare emotion classes matter
                - **BiLSTM and CNN-LSTM bridge the gap**: both outperform classical ML on Macro F1 (0.4548 / 0.4428) while staying below transformers, confirming that sequence modeling over bag-of-words helps even without pre-training
                - **Logistic Regression is the weakest** (Macro F1: 0.2388) — it struggles most with rare emotion classes despite class-weight balancing and per-class threshold tuning, showing the limits of a linear model on a 28-label imbalanced task
                - **Hamming Loss is low across all models** (0.034–0.047), meaning individual label predictions are mostly correct; the harder challenge is getting the full label set right per sample (exact match / Subset Accuracy)
                - **Class imbalance handling**: LR used no class weights + min threshold 0.45; LinearSVC used `class_weight='balanced'` + Platt calibration + per-class thresholds (min 0.30); XGBoost used per-label `scale_pos_weight`
                - `gratitude` is the easiest emotion to detect (high frequency, distinctive vocabulary); `grief`, `nervousness`, and `pride` are the hardest due to severe class imbalance (fewer than 200 training examples each)
                """
            )


        # -- Tab 3: Mood Journal -----------------------------------------------
        with gr.Tab("Mood Journal"):
            gr.Markdown(
                """
                ## Mood Journal
                Write a short entry about how you're feeling. We'll track your emotional trends over time (up to 7 entries per session).
                """
            )

            journal_state = gr.State([])

            with gr.Row():
                with gr.Column(scale=3):
                    journal_input = gr.Textbox(
                        label="Today's Entry",
                        placeholder="How are you feeling today? Write freely...",
                        lines=5,
                    )
                    log_btn = gr.Button("Log Today's Entry", variant="primary")
                    journal_status = gr.Markdown()

                with gr.Column(scale=2):
                    wellness_output = gr.Markdown("_Log your first entry to see your wellness summary._")

            journal_plot = gr.Plot(label="Emotion Trends")

            log_btn.click(
                fn=log_journal_entry,
                inputs=[journal_input, journal_state],
                outputs=[journal_state, journal_plot, wellness_output, journal_status, journal_input],
            )
            journal_input.submit(
                fn=log_journal_entry,
                inputs=[journal_input, journal_state],
                outputs=[journal_state, journal_plot, wellness_output, journal_status, journal_input],
            )

if __name__ == "__main__":
    demo.launch()
