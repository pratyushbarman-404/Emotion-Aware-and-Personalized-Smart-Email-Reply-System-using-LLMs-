import pandas as pd
import numpy as np

LLAMA_PATH = "data/processed/llm_judge_results.csv"
MISTRAL_PATH = "data/processed/independent_judge_results_mistral.csv"
OUTPUT_PATH = "data/processed/judge_agreement.csv"

def main():
    llama_df = pd.read_csv(LLAMA_PATH)
    mistral_df = pd.read_csv(MISTRAL_PATH)

    # Both files truncate generated_reply to 200 chars -- join on that as the shared key
    llama_df["match_key"] = llama_df["generated_reply"].str[:200]
    mistral_df["match_key"] = mistral_df["generated_reply"].str[:200]

    merged = pd.merge(
        llama_df[["match_key", "detected_emotion", "tone_score"]],
        mistral_df[["match_key", "mistral_score"]],
        on="match_key",
        how="inner"
    )

    print(f"Matched {len(merged)} of {len(llama_df)} Llama rows and {len(mistral_df)} Mistral rows")

    merged["score_diff"] = merged["tone_score"] - merged["mistral_score"]
    merged["exact_agreement"] = merged["score_diff"] == 0
    merged["within_1"] = merged["score_diff"].abs() <= 1

    print("\n=== OVERALL AGREEMENT ===")
    print(f"Exact match: {merged['exact_agreement'].mean()*100:.1f}%")
    print(f"Within 1 point: {merged['within_1'].mean()*100:.1f}%")
    print(f"Mean absolute difference: {merged['score_diff'].abs().mean():.2f}")
    print(f"Correlation (Llama vs Mistral scores): {merged['tone_score'].corr(merged['mistral_score']):.3f}")

    print("\n=== AGREEMENT BY EMOTION ===")
    by_emotion = merged.groupby("detected_emotion").agg(
        n=("score_diff", "size"),
        llama_avg=("tone_score", "mean"),
        mistral_avg=("mistral_score", "mean"),
        mean_abs_diff=("score_diff", lambda x: x.abs().mean()),
        exact_agreement_pct=("exact_agreement", lambda x: x.mean()*100),
    ).round(2)
    print(by_emotion)

    merged.to_csv(OUTPUT_PATH, index=False)
    by_emotion.to_csv("data/processed/judge_agreement_by_emotion.csv")
    print(f"\nSaved to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()