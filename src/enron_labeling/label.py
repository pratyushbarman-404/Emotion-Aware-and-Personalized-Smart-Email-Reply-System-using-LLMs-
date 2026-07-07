import os
import time
import json
import pandas as pd
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

INPUT_PATH = "data/processed/enron_sample_clean.csv"
OUTPUT_PATH = "data/processed/enron_labeled.csv"
BATCH_SIZE = 10
MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]  # fallback chain, separate daily quotas
EMOTIONS = ["joy", "sadness", "anger", "fear", "disgust", "surprise", "neutral"]

api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=api_key)

def build_prompt(batch_texts):
    numbered = "\n\n".join([f"[{i+1}] {t[:500]}" for i, t in enumerate(batch_texts)])
    return f"""Classify the dominant emotion in each of the following {len(batch_texts)} emails.
Use only one of these labels: {", ".join(EMOTIONS)}.

Respond with ONLY a JSON array of labels, in order, like this: ["joy", "neutral", "anger"]
No explanation, no extra text, just the JSON array.

Emails:
{numbered}
"""

def label_batch(batch_texts):
    prompt = build_prompt(batch_texts)
    for model in MODELS:
        for attempt in range(2):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                )
                text = response.choices[0].message.content.strip()
                if text.startswith("```"):
                    text = text.strip("`").replace("json", "", 1).strip()
                labels = json.loads(text)
                if len(labels) == len(batch_texts):
                    return labels
            except Exception as e:
                err = str(e)
                if "rate_limit_exceeded" in err or "429" in err:
                    print(f"  {model} hit daily limit, trying next model...")
                    break  # move to next model in the fallback chain
                else:
                    print(f"  Attempt failed on {model}: {e}")
                    time.sleep(5)
    return [None] * len(batch_texts)

def main():
    df = pd.read_csv(INPUT_PATH)

    # Resume support: load existing progress if it exists
    if os.path.exists(OUTPUT_PATH):
        existing = pd.read_csv(OUTPUT_PATH)
        start_idx = existing["groq_label"].notna().sum()
        all_labels = existing["groq_label"].tolist()[:start_idx]
        print(f"Resuming from email {start_idx} (already labeled)")
    else:
        all_labels = []
        start_idx = 0

    texts = df["text"].tolist()
    remaining = texts[start_idx:]

    print(f"Labeling {len(remaining)} remaining emails (of {len(texts)} total)...")

    for i in range(0, len(remaining), BATCH_SIZE):
        batch = remaining[i:i+BATCH_SIZE]
        labels = label_batch(batch)
        all_labels.extend(labels)

        batch_num = i // BATCH_SIZE + 1
        total_batches = (len(remaining) - 1) // BATCH_SIZE + 1
        done = len([l for l in all_labels if l])
        print(f"Batch {batch_num}/{total_batches} done ({done}/{len(texts)} labeled so far)")

        # save progress every 5 batches
        if batch_num % 5 == 0:
            partial_df = df.iloc[:len(all_labels)].copy()
            partial_df["groq_label"] = all_labels
            os.makedirs("data/processed", exist_ok=True)
            partial_df.to_csv(OUTPUT_PATH, index=False)

        time.sleep(2)

    df["groq_label"] = all_labels
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved labeled data to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()