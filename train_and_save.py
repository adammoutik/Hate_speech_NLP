"""
Train and export the notebook's Hate Speech detection models:
1. TF-IDF + Logistic Regression (models/tfidf_lr.joblib)
2. Fine-tuned DistilBERT (models/distilbert/)
3. Sample test messages from OxAISH-AL-LLM/wiki_toxic (models/sample_test_messages.json)

Usage:
    python train_and_save.py               # Trains both TF-IDF+LogReg and DistilBERT
    python train_and_save.py --tfidf-only  # Fast (~10s) TF-IDF+LogReg training only
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

from model_pipeline import DEFAULT_MODEL_DIR, MAX_LENGTH, SocialMediaTextCleaner

MODEL_CHECKP = "distilbert-base-uncased"
TEXT_COLUMN = "comment_text"
LABEL_COLUMN = "label"


def filter_valid_rows(df: pd.DataFrame, is_train: bool = False) -> pd.DataFrame:
    df = df.dropna(subset=[TEXT_COLUMN, LABEL_COLUMN]).copy()
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)
    df = df[df[TEXT_COLUMN].str.strip().str.len() > 0]
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)
    if is_train:
        df = df.drop_duplicates(subset=[TEXT_COLUMN], keep="first")
    return df.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Train and save Hate Speech models from notebook.")
    parser.add_argument("--tfidf-only", action="store_true", help="Only train TF-IDF + Logistic Regression.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Directory to save models.")
    args = parser.parse_args()

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading OxAISH-AL-LLM/wiki_toxic dataset...")
    ds = load_dataset(
        "csv",
        data_files={
            "train": "hf://datasets/OxAISH-AL-LLM/wiki_toxic/train.csv",
            "validation": "hf://datasets/OxAISH-AL-LLM/wiki_toxic/validation.csv",
            "test": "hf://datasets/OxAISH-AL-LLM/wiki_toxic/test.csv",
        },
    )

    df_train = filter_valid_rows(ds["train"].to_pandas(), is_train=True)
    df_val = filter_valid_rows(ds["validation"].to_pandas(), is_train=False)
    df_test = filter_valid_rows(ds["test"].to_pandas(), is_train=False)

    cleaner = SocialMediaTextCleaner(mode="transformer")
    df_train["clean_text"] = cleaner.transform_series(df_train[TEXT_COLUMN])
    df_val["clean_text"] = cleaner.transform_series(df_val[TEXT_COLUMN])
    df_test["clean_text"] = cleaner.transform_series(df_test[TEXT_COLUMN])

    df_train = df_train[df_train["clean_text"].str.len() > 0].reset_index(drop=True)
    df_val = df_val[df_val["clean_text"].str.len() > 0].reset_index(drop=True)
    df_test = df_test[df_test["clean_text"].str.len() > 0].reset_index(drop=True)

    # Save sample test messages for the Streamlit live stream simulation
    toxic_samples = df_test[df_test[LABEL_COLUMN] == 1][TEXT_COLUMN].sample(25, random_state=42).tolist()
    normal_samples = df_test[df_test[LABEL_COLUMN] == 0][TEXT_COLUMN].sample(25, random_state=42).tolist()
    (output_dir / "sample_test_messages.json").write_text(
        json.dumps({"toxic": toxic_samples, "normal": normal_samples}, indent=2),
        encoding="utf-8",
    )

    # 1. Train TF-IDF + Logistic Regression
    print("Training TF-IDF + Logistic Regression...")
    tfidf_vect = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=50000,
        min_df=3,
        max_df=0.95,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    X_train_tfidf = tfidf_vect.fit_transform(df_train["clean_text"])
    X_val_tfidf = tfidf_vect.transform(df_val["clean_text"])
    y_train = df_train[LABEL_COLUMN].values
    y_val = df_val[LABEL_COLUMN].values

    lr_clf = LogisticRegression(
        C=2.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
        n_jobs=-1,
    )
    lr_clf.fit(X_train_tfidf, y_train)
    val_probs_lr = lr_clf.predict_proba(X_val_tfidf)[:, 1]
    lr_macro_f1 = f1_score(y_val, (val_probs_lr >= 0.50).astype(int), average="macro")
    print(f"TF-IDF + LogReg Val Macro F1 (th=0.50): {lr_macro_f1:.4f}")

    joblib.dump({"tfidf_vect": tfidf_vect, "lr_clf": lr_clf}, output_dir / "tfidf_lr.joblib")
    print(f"Saved TF-IDF + LogReg to {output_dir / 'tfidf_lr.joblib'}")

    metadata = {"lr_val_macro_f1": round(float(lr_macro_f1), 4)}

    if not args.tfidf_only:
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            EarlyStoppingCallback,
            Trainer,
            TrainingArguments,
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Training DistilBERT on {device.upper()}...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKP)

        hf_datasets = DatasetDict(
            {
                "train": Dataset.from_pandas(
                    df_train[["clean_text", LABEL_COLUMN]].rename(columns={LABEL_COLUMN: "labels"}),
                    preserve_index=False,
                ),
                "validation": Dataset.from_pandas(
                    df_val[["clean_text", LABEL_COLUMN]].rename(columns={LABEL_COLUMN: "labels"}),
                    preserve_index=False,
                ),
            }
        )

        tokenized_datasets = hf_datasets.map(
            lambda batch: tokenizer(batch["clean_text"], truncation=True, max_length=MAX_LENGTH),
            batched=True,
            batch_size=2000,
            remove_columns=["clean_text"],
        )
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

        train_labels_array = np.array(tokenized_datasets["train"]["labels"])
        class_weights_np = compute_class_weight(
            class_weight="balanced",
            classes=np.unique(train_labels_array),
            y=train_labels_array,
        )
        smoothed_weights_np = np.sqrt(class_weights_np)
        class_weights_tensor = torch.tensor(smoothed_weights_np, dtype=torch.float).to(device)

        class WeightedTrainer(Trainer):
            def __init__(self, class_weights: torch.Tensor, *t_args, **t_kwargs):
                super().__init__(*t_args, **t_kwargs)
                self.class_weights = class_weights

            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                labels = inputs.get("labels")
                outputs = model(**inputs)
                logits = outputs.get("logits")
                loss_fct = nn.CrossEntropyLoss(weight=self.class_weights)
                loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
                return (loss, outputs) if return_outputs else loss

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            return {
                "accuracy": accuracy_score(labels, preds),
                "f1_macro": f1_score(labels, preds, average="macro"),
            }

        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_CHECKP,
            num_labels=2,
            id2label={0: "NON_TOXIC", 1: "TOXIC"},
            label2id={"NON_TOXIC": 0, "TOXIC": 1},
        ).to(device)

        epochs = 3 if device != "cpu" else 1
        batch_size = 128 if device == "cuda" else 16
        use_bf16 = (device == "cuda") and torch.cuda.is_bf16_supported()

        training_args = TrainingArguments(
            output_dir=str(output_dir / "checkpoints"),
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            learning_rate=3e-5,
            lr_scheduler_type="cosine",
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size * 2,
            num_train_epochs=epochs,
            weight_decay=0.01,
            load_best_model_at_end=True,
            metric_for_best_model="f1_macro",
            greater_is_better=True,
            bf16=use_bf16,
            fp16=(device == "cuda" and not use_bf16),
            logging_steps=200,
            report_to="none",
            seed=42,
        )

        trainer = WeightedTrainer(
            class_weights=class_weights_tensor,
            model=model,
            args=training_args,
            train_dataset=tokenized_datasets["train"],
            eval_dataset=tokenized_datasets["validation"],
            processing_class=tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )

        trainer.train()
        bert_dir = output_dir / "distilbert"
        trainer.save_model(str(bert_dir))
        tokenizer.save_pretrained(str(bert_dir))
        eval_metrics = trainer.evaluate()
        metadata["bert_val_macro_f1"] = round(float(eval_metrics.get("eval_f1_macro", 0.0)), 4)
        print(f"Saved DistilBERT model to {bert_dir}")

    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Training and export complete.")


if __name__ == "__main__":
    main()
