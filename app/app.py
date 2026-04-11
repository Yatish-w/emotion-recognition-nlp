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
# DEEP LEARNING — Surender's fine-tuned transformers (loaded from HF Hub)
# ═══════════════════════════════════════════════════════════════════════════════

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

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
    # Model outputs 28 values in GoEmotions label order — matches EMOTION_LABELS directly
    return torch.sigmoid(logits).numpy().astype(float)


def predict_roberta(text: str)    -> np.ndarray: return _predict_transformer(text, "roberta")
def predict_distilbert(text: str) -> np.ndarray: return _predict_transformer(text, "distilbert")
def predict_bert(text: str)       -> np.ndarray: return _predict_transformer(text, "bert")


# ═══════════════════════════════════════════════════════════════════════════════
# UNIFIED PREDICT — called by Gradio
# ═══════════════════════════════════════════════════════════════════════════════

MODEL_OPTIONS = [
    "Logistic Regression",
    "LinearSVC",
    "XGBoost",
    "DistilBERT",
    "BERT",
    "RoBERTa",
]

# Per-model prediction threshold (DL models use fixed thresholds from Surender's training)
_DL_THRESHOLD = {
    "RoBERTa":    0.80,
    "DistilBERT": 0.70,
    "BERT":       0.75,
}

_MODEL_FN = {
    "Logistic Regression": lambda t: predict_classical(t, "lr"),
    "LinearSVC":           lambda t: predict_classical(t, "svm"),
    "XGBoost":             lambda t: predict_classical(t, "xgb"),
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
        return {}, f"⚠️ {e}"
    except FileNotFoundError as e:
        return {}, f"⚠️ Model files not found: {e}"

    label_scores = {EMOTION_LABELS[i]: float(scores[i]) for i in range(len(EMOTION_LABELS))}

    # LR/SVM: sigmoid-normalised scores — positive when score > 0.5 (ratio >= 1.0)
    # XGBoost: raw probabilities vs FALLBACK_THRESHOLD
    # DL transformers: raw sigmoid probabilities vs per-model threshold
    if model_name in ("Logistic Regression", "LinearSVC"):
        cutoff = 0.5
    elif model_name in _DL_THRESHOLD:
        cutoff = _DL_THRESHOLD[model_name]
    else:
        cutoff = FALLBACK_THRESHOLD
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
# ═══════════════════════════════════════════════════════════════════════════════

# Results on GoEmotions test set (5,427 samples)
RESULTS = [
    # model                micro_f1  macro_f1  hamming
    ("Logistic Regression", 0.4033,   0.2173,   0.0344),
    ("LinearSVC",           0.4798,   0.3154,   0.0333),
    ("XGBoost",             0.4212,   0.3222,   0.0342),
    ("DistilBERT",          0.5665,   0.5197,   0.0392),
    ("BERT",                0.5663,   0.5065,   0.0375),
    ("RoBERTa",             0.5678,   0.5252,   0.0367),
]

def _fmt(v):
    return f"{v:.4f}" if v is not None else "—"

def _row(m, mi, ma, h):
    is_classical = m in ("Logistic Regression", "LinearSVC", "XGBoost")
    best_micro = max(r[1] for r in RESULTS)
    best_macro = max(r[2] for r in RESULTS)
    mi_str = f"**{_fmt(mi)}**" if mi == best_micro else _fmt(mi)
    ma_str = f"**{_fmt(ma)}**" if ma == best_macro else _fmt(ma)
    return f"| {m} | {'Classical ML' if is_classical else 'Deep Learning'} | {mi_str} | {ma_str} | {_fmt(h)} |"

METRICS_MD = "| Model | Type | Micro F1 | Macro F1 | Hamming Loss |\n|---|---|---|---|---|\n" + \
    "\n".join(_row(*r) for r in RESULTS)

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
    ["This is so funny I can't stop laughing!", "RoBERTa"],
    ["I'm really scared about what might happen next.", "DistilBERT"],
]

_theme = gr.themes.Base(
    primary_hue="blue",
    secondary_hue="slate",
    neutral_hue="slate",
    font=gr.themes.GoogleFont("Inter"),
).set(
    body_background_fill="#f8fafc",
    block_background_fill="#ffffff",
    block_border_width="1px",
    block_border_color="#e2e8f0",
    block_shadow="0 1px 3px rgba(0,0,0,0.06)",
    button_primary_background_fill="#2563eb",
    button_primary_background_fill_hover="#1d4ed8",
    button_primary_text_color="#ffffff",
)

with gr.Blocks(title="Emotion Recognition in Text", theme=_theme, css="""
    .gradio-container { max-width: 1000px !important; margin: 0 auto; }
    h1 { font-size: 1.6rem !important; font-weight: 700 !important;
         color: #0f172a !important; margin-bottom: 0.1rem !important; }
    .tab-nav button { font-weight: 600 !important; }
""") as demo:
    gr.Markdown("# Emotion Recognition in Text")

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
            gr.Markdown("## Test Set Performance — GoEmotions (5,427 samples)")
            gr.Markdown(METRICS_MD)
            gr.Markdown(
                """
                ### Key Findings
                - **RoBERTa** achieves the best overall performance — highest Micro F1 (0.5678) and Macro F1 (0.5252)
                - All three transformer models achieve **~56% Micro F1**, roughly **+8 points** over the best classical model (LinearSVC)
                - The gap is even larger on Macro F1: transformers score **~0.52 vs ~0.32** — far better on rare emotions
                - **LinearSVC** is the strongest classical model (Micro F1: 0.4798), outperforming LR and XGBoost
                - Classical models struggle on low-frequency emotions (grief, nervousness, pride) — transformers handle them significantly better
                - Threshold tuning gave all models a ~0.026 Macro F1 boost over the default 0.5 cutoff
                """
            )

            gr.Markdown("### Per-Emotion F1 — Classical ML Models")
            if os.path.exists(_CHART_PATH):
                gr.Image(value=_CHART_PATH, label="Per-Emotion F1 Comparison", show_label=False)
            else:
                gr.Markdown("_Chart will appear here once the classical_ml notebook has been run._")

if __name__ == "__main__":
    demo.launch()
