import torch


class FloatLabelCollator:
    """Collator that casts multi-label targets to float32 for BCEWithLogitsLoss."""

    def __call__(self, features):
        return {
            "input_ids": torch.stack([f["input_ids"] for f in features]),
            "attention_mask": torch.stack([f["attention_mask"] for f in features]),
            "labels": torch.stack([f["labels"] for f in features]).float(),
        }
