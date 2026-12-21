from datasets import load_dataset
from transformers import AutoTokenizer

from config import DATASET_NAME, DATASET_CONFIG, NUM_LABELS, MAX_LENGTH


def load_and_tokenize(model_name: str):
    """Load GoEmotions and return (tokenized_dataset, tokenizer)."""
    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def preprocess(examples):
        tokenized = tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )
        labels_batch = []
        for labels in examples["labels"]:
            one_hot = [0.0] * NUM_LABELS
            for l in labels:
                one_hot[l] = 1.0
            labels_batch.append(one_hot)
        tokenized["labels"] = labels_batch
        return tokenized

    tokenized = dataset.map(preprocess, batched=True)
    tokenized.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    return tokenized, tokenizer
