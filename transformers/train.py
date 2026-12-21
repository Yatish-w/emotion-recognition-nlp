import argparse
import gc
import json
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, hamming_loss
from transformers import AutoModelForSequenceClassification, Trainer, TrainerCallback, TrainingArguments

from config import (
    EVAL_BATCH_SIZE,
    LEARNING_RATE,
    MODEL_ALIASES,
    NUM_EPOCHS,
    NUM_LABELS,
    POS_WEIGHT_PATH,
    SIGMOID_THRESHOLD,
    TRAIN_BATCH_SIZE,
    WARMUP_STEPS,
    WEIGHT_DECAY,
)
from data.prepare import load_and_tokenize
from models.collator import FloatLabelCollator


class WeightedTrainer(Trainer):
    """Trainer that applies per-label pos_weight to BCEWithLogitsLoss.

    HuggingFace's default multi_label_classification loss does not expose
    pos_weight.  This subclass pops the labels from the batch, runs the
    forward pass to get logits, then computes BCEWithLogitsLoss with the
    class-frequency-derived pos_weight tensor.  Rare emotions receive a
    higher weight so the model devotes more gradient signal to them.
    """

    def __init__(self, pos_weight: torch.Tensor, **kwargs):
        super().__init__(**kwargs)
        self.pos_weight = pos_weight

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=self.pos_weight.to(outputs.logits.device)
        )
        loss = loss_fn(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss


class JsonLoggerCallback(TrainerCallback):
    def __init__(
        self,
        log_path: str,
        model_name: str,
        experiment: str | None = None,
        learning_rate: float | None = None,
        num_epochs: int | None = None,
    ):
        self.log_path = log_path
        self.entries = []
        self.meta = {
            "model": model_name,
            "experiment": experiment,
            "learning_rate": learning_rate,
            "num_epochs": num_epochs,
            "started_at": datetime.now().isoformat(),
        }

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            self.entries.append({"step": state.global_step, **logs})

    def on_train_end(self, args, state, control, **kwargs):
        self.meta["finished_at"] = datetime.now().isoformat()
        self.meta["best_metric"] = state.best_metric
        self.meta["best_model_checkpoint"] = state.best_model_checkpoint
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        with open(self.log_path, "w") as f:
            json.dump({"meta": self.meta, "log": self.entries}, f, indent=2)
        print(f"Log saved to {self.log_path}")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = 1 / (1 + np.exp(-logits))
    preds = (probs >= SIGMOID_THRESHOLD).astype(int)
    labels = labels.astype(int)
    return {
        "micro_f1": f1_score(labels, preds, average="micro", zero_division=0),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(labels, preds, average="weighted", zero_division=0),
        "hamming_loss": hamming_loss(labels, preds),
    }


def load_pos_weight(max_weight: float | None = None) -> torch.Tensor | None:
    """Load pos_weight tensor from POS_WEIGHT_PATH if it exists.

    Returns None if the file is not found (training falls back to unweighted loss).
    Run analyze_data.py first to generate the file.

    Args:
        max_weight: If set, caps each weight at this value before returning.
                    Prevents extremely rare labels (e.g. grief ~200×) from
                    dominating training and causing over-prediction.
    """
    if not os.path.exists(POS_WEIGHT_PATH):
        print(f"Warning: '{POS_WEIGHT_PATH}' not found. "
              "Run analyze_data.py to generate it. Training without pos_weight.")
        return None
    from config import LABEL_NAMES
    with open(POS_WEIGHT_PATH) as f:
        pw_dict = json.load(f)
    weights = [pw_dict[name] for name in LABEL_NAMES]
    if max_weight is not None:
        n_clipped = sum(1 for w in weights if w > max_weight)
        weights = [min(w, max_weight) for w in weights]
        print(f"pos_weight capped at {max_weight}× ({n_clipped} labels clipped)")
    return torch.tensor(weights, dtype=torch.float32)


def train(
    model_name: str,
    learning_rate: float = LEARNING_RATE,
    num_epochs: int = NUM_EPOCHS,
    experiment: str | None = None,
    max_weight: float | None = None,
    use_pos_weight: bool = True,
):
    short_name = model_name.split("/")[-1]
    run_dir = f"runs/{experiment}" if experiment else f"runs/{short_name}"

    print(f"\n{'='*60}")
    print(f"Experiment:    {experiment or '(none)'}")
    print(f"Model:         {model_name}")
    print(f"Learning rate: {learning_rate}")
    print(f"Epochs:        {num_epochs}")
    print(f"pos_weight:    {'disabled' if not use_pos_weight else f'enabled (cap={max_weight}×)' if max_weight else 'enabled (uncapped)'}")
    print(f"Output:        {run_dir}/")
    print(f"{'='*60}")

    tokenized, tokenizer = load_and_tokenize(model_name)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=NUM_LABELS,
        problem_type="multi_label_classification",
    )
    print(f"Parameters: {model.num_parameters():,}")

    training_args = TrainingArguments(
        output_dir=f"{run_dir}/checkpoints",
        num_train_epochs=num_epochs,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        learning_rate=learning_rate,
        warmup_steps=WARMUP_STEPS,
        weight_decay=WEIGHT_DECAY,
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="weighted_f1",
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    pos_weight = load_pos_weight(max_weight=max_weight) if use_pos_weight else None
    log_path = f"{run_dir}/log.json"

    trainer_cls = WeightedTrainer if pos_weight is not None else Trainer
    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        compute_metrics=compute_metrics,
        data_collator=FloatLabelCollator(),
        callbacks=[JsonLoggerCallback(
            log_path, model_name,
            experiment=experiment,
            learning_rate=learning_rate,
            num_epochs=num_epochs,
        )],
    )
    if pos_weight is not None:
        trainer_kwargs["pos_weight"] = pos_weight

    trainer = trainer_cls(**trainer_kwargs)

    print(f"Training {model_name}...")
    trainer.train()

    save_dir = f"{run_dir}/model"
    trainer.save_model(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Saved to {save_dir}")

    del model
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a transformer for GoEmotions multi-label classification")
    parser.add_argument("--model", required=True, help="HuggingFace model name or alias (e.g. distilbert, roberta-base)")
    parser.add_argument("--learning_rate", type=float, default=LEARNING_RATE,
                        help=f"Learning rate (default: {LEARNING_RATE})")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS,
                        help=f"Number of training epochs (default: {NUM_EPOCHS})")
    parser.add_argument("--experiment", default=None,
                        help="Experiment name — sets output dir to runs/{experiment}/")
    parser.add_argument("--max_weight", type=float, default=None,
                        help="Cap pos_weight per label at this value (e.g. 10.0). Prevents rare labels from dominating.")
    parser.add_argument("--no_pos_weight", action="store_true",
                        help="Disable pos_weight entirely (standard unweighted BCEWithLogitsLoss)")
    args = parser.parse_args()
    model_name = MODEL_ALIASES.get(args.model, args.model)
    train(
        model_name,
        learning_rate=args.learning_rate,
        num_epochs=args.epochs,
        experiment=args.experiment,
        max_weight=args.max_weight,
        use_pos_weight=not args.no_pos_weight,
    )
