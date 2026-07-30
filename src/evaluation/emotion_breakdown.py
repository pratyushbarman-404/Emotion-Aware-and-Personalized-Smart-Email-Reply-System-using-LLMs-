import pandas as pd

EVAL_RESULTS_PATH = "data/processed/eval_results.csv"
LLM_JUDGE_PATH = "data/processed/llm_judge_results.csv"
RETRIEVAL_JUDGE_PATH = "data/processed/retrieval_judge_results.csv"

def main():
    df = pd.read_csv(EVAL_RESULTS_PATH)

    print("=== Automatic metrics by detected emotion ===\n")
    breakdown = df.groupby("detected_emotion").agg(
        count=("detected_emotion", "size"),
        rougeL=("rougeL_f1", "mean"),
        bleu=("bleu", "mean"),
        content_sim=("content_cosine_similarity", "mean"),
        style_sim=("style_cosine_similarity", "mean"),
    ).round(3)
    print(breakdown)

    try:
        judge_df = pd.read_csv(LLM_JUDGE_PATH)
        if "detected_emotion" in judge_df.columns:
            print("\n=== Tone LLM-judge score by emotion ===\n")
            tone_breakdown = judge_df.groupby("detected_emotion").agg(
                count=("detected_emotion", "size"),
                avg_tone_score=("tone_score", "mean"),
            ).round(2)
            print(tone_breakdown)
    except FileNotFoundError:
        print("\n(llm_judge_results.csv not found, skipping tone breakdown)")

    breakdown.to_csv("data/processed/emotion_breakdown.csv")
    print("\nSaved breakdown to data/processed/emotion_breakdown.csv")

if __name__ == "__main__":
    main()