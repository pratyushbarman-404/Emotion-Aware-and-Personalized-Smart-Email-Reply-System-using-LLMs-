import pandas as pd

df = pd.read_csv("data/processed/eval_pairs.csv")
print(df.shape)
print(df.columns.tolist())

for i in [0, 1, 2]:
    print(f"\n=== Pair {i} ===")
    print("INCOMING:", df.iloc[i]["incoming_email"][:300])
    print("\nREAL REPLY:", df.iloc[i]["real_reply"][:300])
    print("SENDER:", df.iloc[i]["sender"])
    print("-" * 60)