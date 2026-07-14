import pandas as pd

df = pd.read_csv("data/processed/synthetic_emails.csv")
print("Total emails:", len(df))
print("\nCount per emotion:")
print(df["emotion"].value_counts())
print("\nPercentage per emotion:")
print(df["emotion"].value_counts(normalize=True).mul(100).round(1))