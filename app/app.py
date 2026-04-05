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

THRESHOLD = 0.30   # minimum score to show a label; show top-3 if nothing clears it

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
    base = os.path.join(os.path.dirname(__file__), "classical_models")
    _classical_cache["tfidf"] = joblib.load(os.path.join(base, "tfidf_vectorizer.pkl"))
    _classical_cache["mlb"]   = joblib.load(os.path.join(base, "mlb.pkl"))
    _classical_cache["lr"]    = joblib.load(os.path.join(base, "logistic_regression.pkl"))
    _classical_cache["svm"]   = joblib.load(os.path.join(base, "svm.pkl"))
    _classical_cache["xgb"]   = joblib.load(os.path.join(base, "xgboost.pkl"))
    return _classical_cache


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def predict_classical(text: str, model_key: str) -> np.ndarray:
    """Returns probability array of shape (28,) for classical models."""
    cache = _load_classical()
    X = cache["tfidf"].transform([clean_text(text)])

    if model_key == "svm":
        # LinearSVC has no predict_proba; normalise decision scores via sigmoid
        scores = _sigmoid(cache["svm"].decision_function(X)[0])
    elif model_key == "lr":
        scores = cache["lr"].predict_proba(X)[0]
    elif model_key == "xgb":
        scores = cache["xgb"].predict_proba(X)[0]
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

    above = {k: v for k, v in label_scores.items() if v >= THRESHOLD}
    if not above:
        # Nothing crossed threshold — show top 3 anyway
        above = dict(sorted(label_scores.items(), key=lambda x: x[1], reverse=True)[:3])

    above = dict(sorted(above.items(), key=lambda x: x[1], reverse=True))
    predicted_str = ", ".join(f"**{k}**" for k in above)
    return above, f"Detected: {predicted_str}"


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
        Classical ML models by Yatish · Deep Learning models by Surender
        """
    )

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
            label_output = gr.Label(label="Emotion Scores (top predictions)", num_top_classes=10)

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

    gr.Markdown(
        """
        ---
        **Models available:**
        | Model | Type | Status |
        |---|---|---|
        | Logistic Regression | Classical ML (TF-IDF) | ✅ Ready |
        | LinearSVC | Classical ML (TF-IDF) | ✅ Ready |
        | XGBoost | Classical ML (TF-IDF) | ✅ Ready |
        | BiLSTM | Deep Learning (PyTorch) | 🔜 Coming soon |
        | DistilBERT | Transformer (HuggingFace) | 🔜 Coming soon |
        | RoBERTa | Transformer (HuggingFace) | 🔜 Coming soon |
        """
    )

if __name__ == "__main__":
    demo.launch()
