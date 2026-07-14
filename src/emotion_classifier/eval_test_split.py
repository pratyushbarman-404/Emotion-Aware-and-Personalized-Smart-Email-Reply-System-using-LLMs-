from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from datasets import load_dataset
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import torch

model_path = "models/bert_emotion_model"
tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path)

print("Model loaded")

# Reload GoEmotions and reapply the same Ekman mapping
go_emotions = load_dataset("google-research-datasets/go_emotions", "simplified")

goemotions_labels = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral"
]

emotion_to_ekman = {
    "joy": "joy", "admiration": "joy", "amusement": "joy", "approval": "joy",
    "caring": "joy", "desire": "joy", "excitement": "joy", "gratitude": "joy",
    "love": "joy", "optimism": "joy", "pride": "joy", "relief": "joy",
    "anger": "anger", "annoyance": "anger", "disapproval": "anger",
    "disgust": "disgust",
    "fear": "fear", "nervousness": "fear",
    "sadness": "sadness", "disappointment": "sadness", "embarrassment": "sadness",
    "grief": "sadness", "remorse": "sadness",
    "surprise": "surprise", "realization": "surprise", "confusion": "surprise", "curiosity": "surprise",
    "neutral": "neutral",
}

ekman_categories = ["joy", "sadness", "anger", "fear", "disgust", "surprise", "neutral"]
ekman_to_id = {label: i for i, label in enumerate(ekman_categories)}

def map_to_ekman(example):
    first_label_id = example["labels"][0]
    goemotion_name = goemotions_labels[first_label_id]
    ekman_name = emotion_to_ekman[goemotion_name]
    example["ekman_label"] = ekman_to_id[ekman_name]
    return example

go_emotions_mapped = go_emotions.map(map_to_ekman)

def tokenize_function(example):
    return tokenizer(example["text"], padding="max_length", truncation=True, max_length=128)

test_tokenized = go_emotions_mapped["test"].map(tokenize_function, batched=True)
test_tokenized = test_tokenized.remove_columns(["labels"])
test_tokenized = test_tokenized.rename_column("ekman_label", "labels")
test_tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

print(f"Test set size: {len(test_tokenized)}")

# Run predictions using Trainer (no training, just inference)
eval_args = TrainingArguments(output_dir="/tmp/eval_output", per_device_eval_batch_size=16)
trainer = Trainer(model=model, args=eval_args)

predictions = trainer.predict(test_tokenized)
preds = np.argmax(predictions.predictions, axis=1)
labels = predictions.label_ids

print("\n=== TEST SPLIT EVALUATION ===")
print(classification_report(labels, preds, target_names=ekman_categories))
print("\nConfusion Matrix:")
print(confusion_matrix(labels, preds))