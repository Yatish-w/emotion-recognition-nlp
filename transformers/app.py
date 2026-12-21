import numpy as np
import torch
import gradio as gr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABEL_NAMES = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]

MODELS = {
    "e6-roberta (best macro_f1)":   {"repo": "donutglaze/emotion-e6-roberta",    "threshold": 0.80},
    "e7-distilbert (fastest)":      {"repo": "donutglaze/emotion-e7-distilbert",  "threshold": 0.70},
    "e7-bert":                      {"repo": "donutglaze/emotion-e7-bert",        "threshold": 0.75},
}

EXAMPLES = [
    ["I can't believe how amazing this is, I'm so proud of everything we've done!"],
    ["This is absolutely infuriating, I've never been so angry in my life."],
    ["I'm really nervous about the presentation tomorrow."],
    ["Thank you so much, this means the world to me."],
    ["I just found out my dog passed away. I can't stop crying."],
    ["Haha that was genuinely the funniest thing I've seen all week."],
]

_cache: dict = {}


def load_model(model_key: str):
    if model_key not in _cache:
        repo = MODELS[model_key]["repo"]
        tokenizer = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForSequenceClassification.from_pretrained(repo)
        model.eval()
        _cache[model_key] = (tokenizer, model)
    return _cache[model_key]


def predict(text: str, model_key: str) -> dict:
    if not text or not text.strip():
        return {}

    tokenizer, model = load_model(model_key)
    threshold = MODELS[model_key]["threshold"]

    inputs = tokenizer(
        text,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )

    with torch.no_grad():
        logits = model(**inputs).logits.squeeze(0).numpy()

    probs = 1 / (1 + np.exp(-logits))  # sigmoid

    # Return all 28 scores; gr.Label will rank and show top N
    return {LABEL_NAMES[i]: float(probs[i]) for i in range(len(LABEL_NAMES))}


with gr.Blocks(title="Emotion Recognition") as demo:
    gr.Markdown("# Emotion Recognition\nMulti-label emotion classification across 28 emotions (GoEmotions).")

    with gr.Row():
        with gr.Column(scale=1):
            model_selector = gr.Dropdown(
                choices=list(MODELS.keys()),
                value=list(MODELS.keys())[0],
                label="Model",
            )
            text_input = gr.Textbox(
                lines=3,
                placeholder="Type something...",
                label="Input text",
            )
            predict_btn = gr.Button("Predict", variant="primary")

            gr.Examples(
                examples=EXAMPLES,
                inputs=text_input,
                label="Examples",
            )

        with gr.Column(scale=1):
            output = gr.Label(
                num_top_classes=8,
                label="Predicted emotions (top 8 by confidence)",
            )

    predict_btn.click(fn=predict, inputs=[text_input, model_selector], outputs=output)
    text_input.submit(fn=predict, inputs=[text_input, model_selector], outputs=output)

if __name__ == "__main__":
    demo.launch()
