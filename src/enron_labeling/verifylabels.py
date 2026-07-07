import pandas as pd

INPUT_PATH = "data/processed/enron_labeled.csv"
EKMAN_CATEGORIES = ["joy", "sadness", "anger", "fear", "disgust", "surprise", "neutral"]

df = pd.read_csv(INPUT_PATH)

unique_labels = set(df["groq_label"].dropna().unique())
allowed = set(EKMAN_CATEGORIES)

extra_labels = unique_labels - allowed
missing_labels = allowed - unique_labels

print("All unique labels found in the file:")
print(sorted(unique_labels))

if extra_labels:
    print(f"\nExtra labels NOT in your 7 categories: {sorted(extra_labels)}")
    print("Counts for these:")
    print(df[df["groq_label"].isin(extra_labels)]["groq_label"].value_counts())
else:
    print("\nNo extra labels — everything matches your 7 categories.")

if missing_labels:
    print(f"\nNote: these expected categories got zero emails: {sorted(missing_labels)}")