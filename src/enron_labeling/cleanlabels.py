import pandas as pd

INPUT_PATH = "data/processed/enron_labeled.csv"
OUTPUT_PATH = "data/processed/enron_labeled_clean.csv"

EKMAN_CATEGORIES = ["joy", "sadness", "anger", "fear", "disgust", "surprise", "neutral"]

label_cleanup = {
    "concern": "fear",
    "gratitude": "joy",
    "confusion": "surprise",
    "amusement": "joy",
    "admiration": "joy",
    "apologetic": "sadness",
}

def main():
    df = pd.read_csv(INPUT_PATH)
    print("Before cleanup:")
    print(df["groq_label"].value_counts())

    df["groq_label_clean"] = df["groq_label"].replace(label_cleanup)

    unexpected = df[~df["groq_label_clean"].isin(EKMAN_CATEGORIES)]
    if len(unexpected) > 0:
        print(f"\nWarning: {len(unexpected)} rows still unexpected:")
        print(unexpected["groq_label_clean"].value_counts())
    else:
        print("\nAll labels now match the 7 official categories.")

    print("\nAfter cleanup:")
    print(df["groq_label_clean"].value_counts())

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved cleaned data to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()