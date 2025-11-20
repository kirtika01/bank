# train_intent_and_slots.py
"""
End-to-end training script for:
 - Intent classification (DistilBERT)
 - Slot tagging (synthetic BIO labels)
Using local data directory:
 - data/train.csv   (columns: text, category)
 - data/test.csv    (columns: text, category)
 - data/categories.json (list of label names)

Outputs saved to ./artifacts:
 - artifacts/intent_model/   (model + tokenizer + label_map.json)
 - artifacts/slot_model/     (model + tokenizer + slot_label_map.json)
"""

import os
import json
import re
import numpy as np
import pandas as pd
import torch

from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    DataCollatorForTokenClassification,
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from seqeval.metrics import f1_score as seqeval_f1
from seqeval.metrics import classification_report as seqeval_classification_report

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Constants
MODEL_NAME = "distilbert-base-uncased"
ARTIFACT_DIR = "artifacts"
DATA_DIR = "data"
os.makedirs(ARTIFACT_DIR, exist_ok=True)


# -------------------------
# Helper: read categories
# -------------------------
def read_categories(cat_path: str):
    with open(cat_path, "r", encoding="utf-8") as f:
        c = json.load(f)
    # Normalize to a list indexed by integer
    if isinstance(c, dict):
        try:
            items = [c[str(i)] for i in range(len(c))]
            return items
        except Exception:
            return list(c.values())
    elif isinstance(c, list):
        return c
    else:
        raise ValueError("categories.json must be a list or dict")


# -------------------------
# 1. Local dataset loader
# -------------------------
def load_local_banking77(data_dir=DATA_DIR):
    """
    Loads local CSVs and categories.json and returns a DatasetDict.
    Expects train.csv/test.csv columns: text, category (or other candidate)
    """
    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")
    cat_path = os.path.join(data_dir, "categories.json")

    if not os.path.exists(train_path) or not os.path.exists(test_path) or not os.path.exists(cat_path):
        raise FileNotFoundError(f"Ensure {train_path}, {test_path}, and {cat_path} exist.")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    print("train.csv columns:", train_df.columns.tolist())
    print("test.csv columns :", test_df.columns.tolist())

    # candidate column names for label
    candidates = ["label", "category", "intent", "target", "intent_label", "intent_name"]

    label_col = None
    for c in candidates:
        if c in train_df.columns:
            label_col = c
            break

    if label_col is None:
        raise ValueError(
            "No label column found in train.csv. Expected one of: {}. Found columns: {}"
            .format(candidates, train_df.columns.tolist())
        )

    print(f"Using '{label_col}' as label column (found in train.csv).")

    # Load categories.json
    categories = read_categories(cat_path)
    if not isinstance(categories, list):
        raise ValueError("categories.json must be a list of label names.")
    label_list = categories
    label_to_id = {lbl: i for i, lbl in enumerate(label_list)}
    print(f"Loaded {len(label_list)} categories from categories.json")

    # Map train/test labels to integer ids
    # If labels are strings -> map using label_to_id
    if train_df[label_col].dtype == object or isinstance(train_df[label_col].iloc[0], str):
        def map_label(x):
            if x not in label_to_id:
                raise ValueError(f"Label '{x}' not found in categories.json")
            return label_to_id[x]

        train_df["label"] = train_df[label_col].map(map_label)
        test_df["label"] = test_df[label_col].map(map_label)
    else:
        # assume numeric already
        train_df["label"] = train_df[label_col].astype(int)
        test_df["label"] = test_df[label_col].astype(int)

    if "text" not in train_df.columns:
        raise ValueError("No 'text' column found in train.csv. Ensure your CSV has 'text' column.")

    # create validation split (10% of train)
    val_df = train_df.sample(frac=0.1, random_state=42).reset_index(drop=True)
    train_df = train_df.drop(val_df.index).reset_index(drop=True)

    # convert to HF Dataset objects
    train_ds = Dataset.from_pandas(train_df[["text", "label"]])
    val_ds = Dataset.from_pandas(val_df[["text", "label"]])
    test_ds = Dataset.from_pandas(test_df[["text", "label"]])

    ds = DatasetDict({"train": train_ds, "validation": val_ds, "test": test_ds})
    ds.label_list = label_list
    print("Loaded dataset splits: train={}, validation={}, test={}".format(
        len(ds["train"]), len(ds["validation"]), len(ds["test"])
    ))
    return ds


# -------------------------
# 2. Intent Classification
# -------------------------
def tokenize_for_intent(examples, tokenizer, max_length=64):
    return tokenizer(examples["text"], padding=False, truncation=True, max_length=max_length)


def compute_intent_metrics(p):
    preds = np.argmax(p.predictions, axis=1)
    labels = p.label_ids

    accuracy = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted")
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


def train_intent_model(dataset: DatasetDict, model_name=MODEL_NAME):
    print(">>> Preparing intent model and tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    print(">>> Tokenizing for intent...")
    tokenized = dataset.map(lambda x: tokenize_for_intent(x, tokenizer), batched=True)

    # get label names
    try:
        label_list = dataset.label_list
    except Exception:
        unique_labels = sorted(set(tokenized["train"]["label"]))
        label_list = [str(i) for i in unique_labels]

    num_labels = len(label_list)
    print(f">>> Number of intent labels: {num_labels}")

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

    training_args = TrainingArguments(
        output_dir=os.path.join(ARTIFACT_DIR, "intent_ckpt"),
        num_train_epochs=3,
        per_device_train_batch_size=16,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=100,
        save_total_limit=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_intent_metrics,
    )

    print(">>> Training intent model...")
    trainer.train()

    print(">>> Evaluating intent model on test set...")
    test_metrics = trainer.evaluate(tokenized["test"])
    print("Intent test metrics:", test_metrics)

    preds_output = trainer.predict(tokenized["test"])
    y_true = preds_output.label_ids
    y_pred = np.argmax(preds_output.predictions, axis=-1)
    print("Intent classification report:")
    print(classification_report(y_true, y_pred, target_names=label_list))

    # Save model & tokenizer & label map
    intent_dir = os.path.join(ARTIFACT_DIR, "intent_model")
    os.makedirs(intent_dir, exist_ok=True)
    trainer.model.save_pretrained(intent_dir)
    tokenizer.save_pretrained(intent_dir)
    with open(os.path.join(intent_dir, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump({i: label_list[i] for i in range(len(label_list))}, f, indent=2, ensure_ascii=False)

    print("Saved intent model to:", intent_dir)
    return intent_dir


# -------------------------
# 3. Slot Tagging (Synthetic BIO)
# -------------------------
SLOT_LABELS = ["O", "B-AMOUNT", "I-AMOUNT", "B-PRODUCT", "I-PRODUCT"]
slot_label2id = {l: i for i, l in enumerate(SLOT_LABELS)}
slot_id2label = {i: l for i, l in enumerate(SLOT_LABELS)}

number_pattern = re.compile(r"^\d+(\.\d+)?$")
product_keywords = {"account", "card", "credit", "loan", "debit", "transfer"}


def generate_synthetic_slot_labels(tokens):
    """
    tokens: list of word tokens (whitespace split)
    returns: list of BIO labels aligned to tokens
    """
    labels = ["O"] * len(tokens)
    for i, t in enumerate(tokens):
        tt = t.strip(".,$₹").lower()
        if number_pattern.match(tt) or tt.replace(",", "").isdigit():
            labels[i] = "B-AMOUNT"
        elif tt in product_keywords:
            labels[i] = "B-PRODUCT"
    return labels


def tokenize_for_slots_batch(examples, tokenizer, max_length=128):
    """
    Tokenize a batch of texts for token classification.
    We use is_split_into_words=True after splitting on whitespace,
    then align synthetic word-level labels to token-level labels.
    """
    texts = examples["text"]
    words = [t.split() for t in texts]

    tokenized_inputs = tokenizer(
        words,
        is_split_into_words=True,
        truncation=True,
        padding=False,
        max_length=max_length,
        return_attention_mask=True,
    )

    all_labels = []
    for i, w in enumerate(words):
        synth = generate_synthetic_slot_labels(w)
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        aligned = []
        for wid in word_ids:
            if wid is None:
                aligned.append(-100)
            else:
                aligned.append(slot_label2id[synth[wid]])
        all_labels.append(aligned)

    tokenized_inputs["labels"] = all_labels
    return tokenized_inputs


def compute_slots_metrics(p):
    preds = np.argmax(p.predictions, axis=2)
    true = p.label_ids

    true_tags, pred_tags = [], []
    for i in range(len(true)):
        true_seq = []
        pred_seq = []
        for j in range(len(true[i])):
            if true[i][j] == -100:
                continue
            true_seq.append(slot_id2label[int(true[i][j])])
            pred_seq.append(slot_id2label[int(preds[i][j])])
        true_tags.append(true_seq)
        pred_tags.append(pred_seq)

    try:
        print(seqeval_classification_report(true_tags, pred_tags))
    except Exception:
        pass
    return {"slot_f1": seqeval_f1(true_tags, pred_tags)}


def train_slot_model(dataset: DatasetDict, model_name=MODEL_NAME):
    print(">>> Preparing slot model and tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    print(">>> Tokenizing for slot tagging...")
    tokenized_slots = dataset.map(
        lambda x: tokenize_for_slots_batch(x, tokenizer),
        batched=True,
        remove_columns=dataset["train"].column_names,
    )

    model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=len(SLOT_LABELS))

    training_args = TrainingArguments(
        output_dir=os.path.join(ARTIFACT_DIR, "slot_ckpt"),
        num_train_epochs=3,
        per_device_train_batch_size=16,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="slot_f1",
        logging_steps=100,
        save_total_limit=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_slots["train"],
        eval_dataset=tokenized_slots["validation"],
        tokenizer=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=compute_slots_metrics,
    )

    print(">>> Training slot model...")
    trainer.train()

    # Save slot model & tokenizer & label map
    slot_dir = os.path.join(ARTIFACT_DIR, "slot_model")
    os.makedirs(slot_dir, exist_ok=True)
    trainer.model.save_pretrained(slot_dir)
    tokenizer.save_pretrained(slot_dir)
    with open(os.path.join(slot_dir, "slot_label_map.json"), "w", encoding="utf-8") as f:
        json.dump(slot_id2label, f, indent=2, ensure_ascii=False)

    print("Saved slot model to:", slot_dir)
    return slot_dir


# -------------------------
# 4. Main
# -------------------------
def main():
    print("Loading local dataset from:", DATA_DIR)
    dataset = load_local_banking77(DATA_DIR)
    print("Dataset loaded. Splits sizes:", {k: len(dataset[k]) for k in dataset})

    # Train Intent model
    train_intent_model(dataset)

    # Train Slot model (synthetic labels)
    train_slot_model(dataset)

    print("Training complete. Models saved in:", ARTIFACT_DIR)


if __name__ == "__main__":
    main()
