DATASET_NAME = "google-research-datasets/go_emotions"
DATASET_CONFIG = "simplified"

NUM_LABELS = 28
LABEL_NAMES = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]

MAX_LENGTH = 128
TRAIN_BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
NUM_EPOCHS = 3
WARMUP_STEPS = 500
WEIGHT_DECAY = 0.01
SIGMOID_THRESHOLD = 0.5
LEARNING_RATE = 5e-5

POS_WEIGHT_PATH = "pos_weight.json"

MODELS = [
    "distilbert-base-uncased",
    "roberta-base",
    "bert-base-uncased",
]

MODEL_ALIASES = {
    "distilbert": "distilbert-base-uncased",
    "distilbert-base": "distilbert-base-uncased",
    "roberta": "roberta-base",
    "roberta-base": "roberta-base",
    "bert": "bert-base-uncased",
    "bert-base": "bert-base-uncased",
}
