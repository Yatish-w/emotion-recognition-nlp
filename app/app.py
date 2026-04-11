import os
import re
import numpy as np
import joblib
import gradio as gr

# ── Emotion labels (GoEmotions simplified, 28 classes) ───────────────────────
EMOTION_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]

FALLBACK_THRESHOLD  = 0.45  # XGBoost cutoff — raise to reduce over-prediction
XGB_MAX_LABELS      = 5     # cap XGBoost to at most this many predicted emotions
LR_MIN_THRESHOLD    = 0.40  # hard floor for LR per-class thresholds
MIN_TUNED_THRESHOLD = 0.30  # floor for SVM per-class tuned thresholds

# ── Text cleaning — must match training preprocessing exactly ─────────────────
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ═══════════════════════════════════════════════════════════════════════════════
# CLASSICAL ML — model loading & prediction
# ═══════════════════════════════════════════════════════════════════════════════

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
    _classical_cache["lr"]             = joblib.load(os.path.join(base, "logistic_regression_balanced.pkl"))
    _classical_cache["svm"]            = joblib.load(os.path.join(base, "svm_calibrated.pkl"))
    _classical_cache["xgb"]            = joblib.load(os.path.join(base, "xgboost_balanced.pkl"))
    # Per-class tuned thresholds (LR and SVM only)
    _classical_cache["thresholds_lr"]  = np.maximum(joblib.load(os.path.join(base, "thresholds_lr.pkl")),  LR_MIN_THRESHOLD)
    _classical_cache["thresholds_svm"] = np.maximum(joblib.load(os.path.join(base, "thresholds_svm.pkl")), MIN_TUNED_THRESHOLD)
    return _classical_cache


def predict_classical(text: str, model_key: str) -> np.ndarray:
    """
    Returns a probability array of shape (28,) using the best available model:
    - LR:  balanced class weights + per-class tuned thresholds
    - SVM: balanced + Platt-calibrated probabilities + per-class tuned thresholds
    - XGB: balanced scale_pos_weight (no threshold tuning — uses FALLBACK_THRESHOLD)
    """
    cache = _load_classical()
    X     = cache["tfidf"].transform([clean_text(text)])

    if model_key == "lr":
        proba      = cache["lr"].predict_proba(X)[0]          # (28,)
        thresholds = cache["thresholds_lr"]
        # Sigmoid normalization: sigmoid(ratio - 1) maps scores to (0, 1).
        # ratio >= 1.0 (i.e. proba >= threshold) → display score > 0.5.
        # Avoids the raw clip-to-1.0 problem that made everything show as 100%.
        ratio  = proba / np.maximum(thresholds, 1e-6)
        scores = 1.0 / (1.0 + np.exp(-(ratio - 1.0)))
    elif model_key == "svm":
        proba      = cache["svm"].predict_proba(X)[0]         # (28,) — calibrated
        thresholds = cache["thresholds_svm"]
        scores = proba / np.maximum(thresholds, 1e-6)
    elif model_key == "xgb":
        scores = cache["xgb"].predict_proba(X)[0]             # (28,)
    else:
        raise ValueError(f"Unknown classical model key: {model_key}")

    return scores.astype(float)


# ═══════════════════════════════════════════════════════════════════════════════
# DEEP LEARNING — stubs for Surender to implement
# ═══════════════════════════════════════════════════════════════════════════════

_dl_cache = {}

# ── BiLSTM ────────────────────────────────────────────────────────────────────
def predict_bilstm(text: str) -> np.ndarray:
    """
    TODO (Surender): Implement BiLSTM inference.

    Expected steps:
    1. Load vocab.pkl and bilstm.pt from dl_models/
    2. Tokenise `text` using the same vocab used during training
    3. Run forward pass through BiLSTM model
    4. Apply sigmoid to logits → probabilities
    5. Return np.ndarray of shape (28,) with float probabilities

    Example skeleton:
        import torch, pickle
        if "bilstm" not in _dl_cache:
            with open("dl_models/vocab.pkl", "rb") as f:
                _dl_cache["vocab"] = pickle.load(f)
            _dl_cache["bilstm"] = torch.load("dl_models/bilstm.pt", map_location="cpu")
            _dl_cache["bilstm"].eval()
        vocab = _dl_cache["vocab"]
        model = _dl_cache["bilstm"]
        tokens = [vocab.get(w, vocab["<UNK>"]) for w in text.lower().split()]
        x = torch.tensor(tokens).unsqueeze(0)
        with torch.no_grad():
            logits = model(x)
        return torch.sigmoid(logits).squeeze().numpy()
    """
    raise NotImplementedError("BiLSTM model not yet integrated — coming soon.")


# ── DistilBERT ────────────────────────────────────────────────────────────────
def predict_distilbert(text: str) -> np.ndarray:
    """
    TODO (Surender): Implement DistilBERT inference.

    Expected steps:
    1. Load tokenizer + model from dl_models/distilbert_model/
    2. Tokenise `text` (truncation=True, max_length=128)
    3. Run forward pass → logits
    4. Apply sigmoid → probabilities
    5. Return np.ndarray of shape (28,)

    Example skeleton:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch
        if "distilbert" not in _dl_cache:
            path = "dl_models/distilbert_model"
            _dl_cache["distilbert_tok"]   = AutoTokenizer.from_pretrained(path)
            _dl_cache["distilbert_model"] = AutoModelForSequenceClassification.from_pretrained(path)
            _dl_cache["distilbert_model"].eval()
        tok   = _dl_cache["distilbert_tok"]
        model = _dl_cache["distilbert_model"]
        inputs = tok(text, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            logits = model(**inputs).logits
        return torch.sigmoid(logits).squeeze().numpy()
    """
    raise NotImplementedError("DistilBERT model not yet integrated — coming soon.")


# ── RoBERTa ───────────────────────────────────────────────────────────────────
def predict_roberta(text: str) -> np.ndarray:
    """
    TODO (Surender): Implement RoBERTa inference.

    Same pattern as DistilBERT above but point to dl_models/roberta_model/.
    """
    raise NotImplementedError("RoBERTa model not yet integrated — coming soon.")


# ═══════════════════════════════════════════════════════════════════════════════
# UNIFIED PREDICT — called by Gradio
# ═══════════════════════════════════════════════════════════════════════════════

MODEL_OPTIONS = [
    "Logistic Regression",
    "LinearSVC",
    "XGBoost",
    "BiLSTM",
    "DistilBERT",
    "RoBERTa",
]

_MODEL_FN = {
    "Logistic Regression": lambda t: predict_classical(t, "lr"),
    "LinearSVC":           lambda t: predict_classical(t, "svm"),
    "XGBoost":             lambda t: predict_classical(t, "xgb"),
    "BiLSTM":              predict_bilstm,
    "DistilBERT":          predict_distilbert,
    "RoBERTa":             predict_roberta,
}


def predict(text: str, model_name: str):
    if not text.strip():
        return {}, ""

    try:
        scores = _MODEL_FN[model_name](text)
    except NotImplementedError as e:
        return {}, f"⚠️ {e}"
    except FileNotFoundError as e:
        return {}, f"⚠️ Model files not found: {e}"

    label_scores = {EMOTION_LABELS[i]: float(scores[i]) for i in range(len(EMOTION_LABELS))}

    # LR/SVM: sigmoid-normalised scores — positive when score > 0.5 (ratio >= 1.0)
    # XGBoost: raw probabilities compared against FALLBACK_THRESHOLD
    cutoff = 0.5 if model_name in ("Logistic Regression", "LinearSVC") else FALLBACK_THRESHOLD
    above = {k: v for k, v in label_scores.items() if v >= cutoff}
    if not above:
        # Nothing crossed threshold — show top 3 anyway
        above = dict(sorted(label_scores.items(), key=lambda x: x[1], reverse=True)[:3])

    above = dict(sorted(above.items(), key=lambda x: x[1], reverse=True))

    # Cap XGBoost to XGB_MAX_LABELS to prevent over-prediction
    if model_name == "XGBoost":
        above = dict(list(above.items())[:XGB_MAX_LABELS])

    above = {k: float(np.clip(v, 0.0, 1.0)) for k, v in above.items()}
    predicted_str = ", ".join(f"**{k}**" for k in above)
    return above, f"Detected: {predicted_str}"


# ═══════════════════════════════════════════════════════════════════════════════
# ANALYSIS DATA
# Populate DL rows once Surender shares his numbers.
# ═══════════════════════════════════════════════════════════════════════════════

# Results on GoEmotions test set
RESULTS = [
    # model              micro_f1  macro_f1  hamming
    ("Logistic Regression", 0.4033,   0.2173,   0.0344),
    ("LinearSVC",           0.4798,   0.3154,   0.0333),
    ("XGBoost",             0.4212,   0.3222,   0.0342),
    # TODO (Surender): replace None values with actual numbers
    ("BiLSTM",              None,     None,     None),
    ("DistilBERT",          None,     None,     None),
    ("RoBERTa",             None,     None,     None),
]

def _fmt(v):
    return f"{v:.4f}" if v is not None else "—"

METRICS_MD = """
| Model | Type | Micro F1 | Macro F1 | Hamming Loss |
|---|---|---|---|---|
""" + "\n".join(
    f"| {m} | {'Classical ML' if m in ('Logistic Regression','LinearSVC','XGBoost') else 'Deep Learning'} "
    f"| {_fmt(mi)} | {_fmt(ma)} | {_fmt(h)} |"
    for m, mi, ma, h in RESULTS
)

# Path to the per-emotion F1 chart generated by the classical_ml notebook
_CHART_PATH = os.path.join(os.path.dirname(__file__), "classical_models", "per_emotion_f1_comparison.png")

# ═══════════════════════════════════════════════════════════════════════════════
# GRADIO UI
# ═══════════════════════════════════════════════════════════════════════════════

EXAMPLES = [
    ["I just got promoted at work, this is the best day ever!", "LinearSVC"],
    ["I'm so frustrated with this situation, nothing ever works out.", "LinearSVC"],
    ["Thank you so much for helping me, I really appreciate it.", "LinearSVC"],
    ["I can't believe they would do something like that, it's disgusting.", "XGBoost"],
    ["I'm not sure what to think about this whole situation.", "Logistic Regression"],
    ["This is so funny I can't stop laughing!", "LinearSVC"],
    ["I'm really scared about what might happen next.", "XGBoost"],
]

with gr.Blocks(title="Emotion Recognition in Text", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # Emotion Recognition in Text
        **CS6120 NLP Project · Northeastern University**
        Predicts emotions from the [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) taxonomy (28 labels).
        Classical ML by Yatish · Deep Learning by Surender
        """
    )

    with gr.Tabs():

        # ── Tab 1: Predict ────────────────────────────────────────────────────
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
                        label="Emotion Scores (top predictions)",
                        num_top_classes=10,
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

        # ── Tab 2: Model Analysis ─────────────────────────────────────────────
        with gr.Tab("Model Analysis"):
            gr.Markdown(
                """
                ## Test Set Performance (GoEmotions — 5,427 samples)
                All models evaluated with the same metrics for a fair comparison.
                Deep Learning results will be added once training is complete.
                """
            )
            gr.Markdown(METRICS_MD)

            gr.Markdown(
                """
                ### Key Findings
                - **LinearSVC** achieves the best Micro F1 (0.48) — strongest on high-frequency emotions
                - **XGBoost** achieves the best Macro F1 (0.32) — better balance across rare emotions
                - **Logistic Regression** is weakest overall, especially on Macro F1 (0.22)
                - All classical models struggle on rare emotions (grief, nervousness, pride) due to limited training examples — expected improvement with DL models
                - **59.5%** of test samples were misclassified by all 3 classical models, often on ambiguous or multi-label examples
                """
            )

            gr.Markdown("### Per-Emotion F1 — Classical ML Models")
            if os.path.exists(_CHART_PATH):
                gr.Image(value=_CHART_PATH, label="Per-Emotion F1 Comparison", show_label=False)
            else:
                gr.Markdown("_Chart will appear here once the classical_ml notebook has been run._")

if __name__ == "__main__":
    demo.launch()
