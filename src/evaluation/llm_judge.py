import pandas as pd
import os
import sys
import json
import time
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

sys.path.append("src/tone_rulebook")
from tone_rulebook import get_tone_instruction

INPUT_PATH = "data/processed/eval_results.csv"
OUTPUT_PATH = "data/processed/llm_judge_results.csv"
MODEL = "llama-3.3-70b-versatile"
FALLBACK_MODEL = "llama-3.1-8b-instant"

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def build_judge_prompt(generated_reply, detected_emotion, tone_instruction):
    return f"""You are evaluating whether a generated email reply matches its intended tone.

Detected emotion in the original email: {detected_emotion}
Tone instruction the reply was supposed to follow: "{tone_instruction}"

Generated reply:
\"\"\"{generated_reply}\"\"\"

On a scale of 1 to 5, how well does the generated reply follow the tone instruction above?
1 = does not follow the tone instruction at all
3 = partially follows it
5 = follows it very well

Respond with ONLY a JSON object like this: {{"score": 4, "reason": "brief one-sentence reason"}}
No other text.
"""

def judge_reply(generated_reply, detected_emotion, tone_instruction, retries=2):
    prompt = build_judge_prompt(generated_reply, detected_emotion, tone_instruction)
    for model in [MODEL, FALLBACK_MODEL]:
        for attempt in range(retries):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                )
                text = response.choices[0].message.content.strip()
                if text.startswith("```"):
                    text = text.strip("`").replace("json", "", 1).strip()
                result = json.loads(text)
                return result.get("score"), result.get("reason")
            except Exception as e:
                err = str(e)
                if "rate_limit_exceeded" in err or "429" in err:
                    print(f"  {model} hit daily limit, trying next model...")
                    break
                else:
                    time.sleep(3)
    return None, None

def main():
    df = pd.read_csv(INPUT_PATH)

    if os.path.exists(OUTPUT_PATH):
        results = pd.read_csv(OUTPUT_PATH).to_dict("records")
        done_count = len(results)
        print(f"Resuming — {done_count} already judged.")
    else:
        results = []
        done_count = 0

    remaining = df.iloc[done_count:]

    for i, row in remaining.iterrows():
        emotion = row["detected_emotion"]
        tone_instruction = get_tone_instruction(emotion)
        score, reason = judge_reply(row["generated_reply"], emotion, tone_instruction)

        if score is None:
            print(f"Stopped at {len(results)} — daily limits exhausted on both models.")
            pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)
            return

        results.append({
            "generated_reply": row["generated_reply"][:200],
            "detected_emotion": emotion,
            "tone_instruction": tone_instruction,
            "tone_score": score,
            "judge_reason": reason,
        })

        print(f"{len(results)}/{len(df)} - Score: {score} - {reason}")

        if len(results) % 10 == 0:
            pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\n=== SUMMARY ===")
    print(f"Total judged: {len(results_df)}")
    print(f"Average tone appropriateness score (1-5): {results_df['tone_score'].mean():.2f}")
    print("\nScore distribution:")
    print(results_df["tone_score"].value_counts().sort_index())

if __name__ == "__main__":
    main()