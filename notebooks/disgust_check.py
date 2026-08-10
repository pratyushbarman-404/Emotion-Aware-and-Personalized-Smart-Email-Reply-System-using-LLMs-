import pandas as pd
df = pd.read_csv("data/processed/eval_results.csv")
print(df["detected_emotion"].value_counts())