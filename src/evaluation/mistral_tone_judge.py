import pandas as pd
import os
import sys
import time
import json
from dotenv import load_dotenv
from mistralai.client import Mistral

sys.path.append("src/tone_rulebook")
from tone_rulebook import get_tone_instruction

load_dotenv()

INPUT_PATH = "data/processed/eval_results.csv"
OUTPUT_PATH = "data/processed/independent_judge_results_mistral.csv"
SAMPLE_SIZE = 500
MODEL = "mistral-large-latest"

api_key = os.getenv("MISTRAL_API_KEY")
client = Mistral(api_key=api_key)

def build_prompt(generated_reply, detected_emotion, tone_instruction):
    return f"""You are evaluating whether a generated email reply matches its intended tone.

Detected emotion: {detected_emotion}
Tone instruction the reply was supposed to follow: "{tone_instruction}"

Generated reply:
\"\"\"{generated_reply}\"\"\"

On a scale of 1 to 5, how well does the generated reply follow the tone instruction above?
Respond with ONLY a JSON object like this: {{"score": 4, "reason": "brief one-sentence reason"}}
No other text.
"""

def judge_reply(generated_reply, detected_emotion, tone_instruction, retries=3):
    prompt = build_prompt(generated_reply, detected_emotion, tone_instruction)
    for attempt in range(retries):
        try:
            response = client.chat.complete(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.choices[0].message.content.strip()
            if text.startswith("```"):
                text = text.strip("`").replace("json", "", 1).strip()
            result = json.loads(text)
            return result.get("score"), result.get("reason")
        except Exception as e:
            print(f"  Attempt {attempt+1} failed: {e}")
            time.sleep(15)
    return None, None

def main():
    df = pd.read_csv(INPUT_PATH)

    if os.path.exists(OUTPUT_PATH):
        results = pd.read_csv(OUTPUT_PATH).to_dict("records")
        done_count = len(results)
        print(f"Resuming -- {done_count} already judged.")
    else:
        results = []
        done_count = 0

    sample = df.sample(n=min(SAMPLE_SIZE, len(df)), random_state=42).reset_index(drop=True)

    for i, row in sample.iloc[done_count:].iterrows():
        tone_instruction = get_tone_instruction(row["detected_emotion"])
        score, reason = judge_reply(row["generated_reply"], row["detected_emotion"], tone_instruction)

        if score is None:
            print(f"Stopped at {len(results)} -- repeated failures, saving progress.")
            pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)
            return

        results.append({
            "generated_reply": row["generated_reply"][:200],
            "detected_emotion": row["detected_emotion"],
            "tone_instruction": tone_instruction,
            "mistral_score": score,
            "reason": reason,
        })
        print(f"{len(results)}/{SAMPLE_SIZE} - Score: {score} - {reason}")

        if len(results) % 5 == 0:
            pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)

        time.sleep(31)  # stay under Mistral's 2 requests/minute free tier limit

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\n=== SUMMARY ===")
    print(f"Judged: {len(results_df)}")
    print(f"Average Mistral tone score: {results_df['mistral_score'].mean():.2f}")
    print(f"Compare against Llama-judged average: 3.81 (full 500)")

if __name__ == "__main__":
    main()