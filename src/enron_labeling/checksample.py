import pandas as pd

df = pd.read_csv("data/processed/enron_sample.csv")
print(df.shape)
print(df["text"].iloc[0])
print("---")
print(df["text"].iloc[1])