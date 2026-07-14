import pandas as pd

df = pd.read_csv("data/processed/enron_sample_clean.csv")
print("Total rows:", len(df))
print("Columns:", df.columns.tolist())

print("\n--- Random sample of 5 emails ---")
sample = df.sample(5, random_state=1)
for i, row in sample.iterrows():
    print(f"\n[{i}] {row['text'][:400]}")
    print("-" * 60)