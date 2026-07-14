import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import pickle
import os

ENRON_PATH = "data/processed/enron_sample_clean.csv"
SYNTHETIC_PATH = "data/processed/synthetic_emails.csv"
OUTPUT_PATH = "data/processed/retrieval_index.pkl"

model = SentenceTransformer("all-MiniLM-L6-v2")

def main():
    enron_df = pd.read_csv(ENRON_PATH)
    enron_df = enron_df.rename(columns={"text": "reply_text"})
    enron_df["source"] = "enron"

    synthetic_df = pd.read_csv(SYNTHETIC_PATH)
    synthetic_df = synthetic_df.rename(columns={"text": "reply_text"})
    synthetic_df["source"] = "synthetic"

    combined = pd.concat([
        enron_df[["reply_text", "source"]],
        synthetic_df[["reply_text", "source"]]
    ], ignore_index=True)

    combined = combined.dropna(subset=["reply_text"])
    print(f"Total past replies to index: {len(combined)}")

    print("Computing embeddings...")
    embeddings = model.encode(combined["reply_text"].tolist(), show_progress_bar=True)

    os.makedirs("data/processed", exist_ok=True)
    with open(OUTPUT_PATH, "wb") as f:
        pickle.dump({"texts": combined["reply_text"].tolist(), "sources": combined["source"].tolist(), "embeddings": embeddings}, f)

    print(f"Saved index with {len(combined)} entries to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()