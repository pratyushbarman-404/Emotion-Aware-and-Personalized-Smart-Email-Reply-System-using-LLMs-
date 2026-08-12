import pandas as pd
import sys
import os
import json
import time
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

sys.path.append("src/generation")
sys.path.append("src/tone_rulebook")

import generate_reply as gr
from tone_rulebook_v4 import get_tone_instruction as get_tone_instruction_v4

gr.get_tone_instruction = get_tone_instruction_v4

EVAL_RESULTS_PATH = "data/processed/eval_results.csv"
EVAL_PAIRS_PATH = "data/processed/eval_pairs.csv"
OUTPUT_PATH = "data/processed/anger_surprise_fix_results.csv"
MODEL = "llama-3.3-70b-versatile"
FALLBACK_MODEL = "llama-3.1-8b-instant"
TARGET_EMOTIONS = ["anger", "surprise"]

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def build_judge_prompt(generated_reply, tone_instruction):
    return f"""Tone instruction the reply was supposed to follow: "{tone_instruction}"

Generated reply:
\"\"\"{generated_reply}\"\"\"

On a scale of 1 to 5, how well does the generated reply follow the tone instruction above?
Respond with ONLY a JSON object: {{"score": 4, "reason": "brief reason"}}
"""

def judge_reply(generated_reply, tone_instruction, retries=2):
    prompt = build_judge_prompt(generated_reply, tone_instruction)
    for model in [MODEL, FALLBACK_MODEL]:
        for attempt in range(retries):
            try:
                response = client.chat.completions.create(
                    model=model, messages=[{"role": "user", "content": prompt}], temperature=0,
                )
                text = response.choices[0].message.content.strip()
                if text.startswith("```"):
                    text = text.strip("`").replace("json", "", 1).strip()
                result = json.loads(text)
                return result.get("score"), result.get("reason")
            except Exception as e:
                if "rate_limit_exceeded" in str(e) or "429" in str(e):
                    break
                time.sleep(3)
    return None, None

def main():
    df = pd.read_csv(EVAL_RESULTS_PATH)
    target_df = df[df["detected_emotion"].isin(TARGET_EMOTIONS)].reset_index(drop=True)
    print(f"Found {len(target_df)} anger+surprise emails to re-test")

    pairs_df = pd.read_csv(EVAL_PAIRS_PATH)

    if os.path.exists(OUTPUT_PATH):
        results = pd.read_csv(OUTPUT_PATH).to_dict("records")
        done_count = len(results)
        print(f"Resuming -- {done_count} already done")
    else:
        results = []
        done_count = 0

    for i, row in target_df.iloc[done_count:].iterrows():
        matches = pairs_df[pairs_df["incoming_email"].str.startswith(row["incoming_email"][:50])]
        if matches.empty:
            continue
        incoming_email = matches.iloc[0]["incoming_email"]

        output = gr.generate_reply(incoming_email)
        new_reply = output["generated_reply"]

        score, reason = judge_reply(new_reply, output["tone_instruction"])
        if score is None:
            print(f"Stopped at {len(results)} -- daily limit hit")
            pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)
            return

        results.append({
            "incoming_email": incoming_email[:150],
            "detected_emotion": row["detected_emotion"],
            "old_reply": row["generated_reply"],
            "new_reply": new_reply,
            "new_tone_score": score,
            "reason": reason,
        })
        print(f"{len(results)}/{len(target_df)} - {row['detected_emotion']} - New score: {score} - {reason}")

        if len(results) % 10 == 0:
            pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print(f"\n=== SUMMARY ===")
    by_emotion = results_df.groupby("detected_emotion")["new_tone_score"].agg(["count", "mean"]).round(2)
    print(by_emotion)
    print(f"\nBaselines: anger=3.91, surprise=4.04")

if __name__ == "__main__":
    main()