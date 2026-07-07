import pandas as pd

df = pd.read_csv("data/processed/enron_labeled.csv")

print("Total emails:", len(df))
print("\nLabel counts:")
print(df["groq_label"].value_counts())

print("\nLabel percentages:")
print(df["groq_label"].value_counts(normalize=True).mul(100).round(1))