import os
import json
import time
import random
import pandas as pd
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

OUTPUT_PATH = "data/processed/synthetic_emails.csv"
MODEL = "llama-3.3-70b-versatile"
FALLBACK_MODEL = "llama-3.1-8b-instant"

api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=api_key)

# Even spread across all 7 emotions -- this is for retrieval/personalization,
# not classifier training, so no need to weight toward any particular class
EMOTIONS = ["joy", "sadness", "anger", "fear", "disgust", "surprise", "neutral"]
TARGET_PER_EMOTION = 200  # ~1,400 total

SCENARIOS = ["family", "friends", "social plans", "casual catch-up", "personal favor or request", "everyday life update"]
BATCH_SIZE = 15

def build_prompt(emotion, scenario, count):
    return f"""Generate {count} short, realistic personal emails (not corporate/work emails) that read as REPLIES to a previous message, expressing the emotion: {emotion}.
Scenario theme: {scenario}.
Write them as if responding to something someone else said or asked -- natural, conversational, like a reply in an ongoing email exchange between friends or family.
Vary the length (some short, some medium), tone, and phrasing naturally, like real people write.
Do not label them explicitly -- just write natural reply text.

Respond with ONLY a JSON array of strings, one email per item, like this:
["reply text 1", "reply text 2", ...]
No explanation, no extra text, just the JSON array.
"""

def generate_batch(emotion, scenario, count, retries=2):
    prompt = build_prompt(emotion, scenario, count)
    for model in [MODEL, FALLBACK_MODEL]:
        for attempt in range(retries):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.9,
                )
                text = response.choices[0].message.content.strip()
                if text.startswith("```"):
                    text = text.strip("`").replace("json", "", 1).strip()
                emails = json.loads(text)
                return emails
            except Exception as e:
                err = str(e)
                if "rate_limit_exceeded" in err or "429" in err:
                    print(f"  {model} hit rate/daily limit, trying next model...")
                    break
                else:
                    print(f"  Attempt failed on {model}: {e}")
                    time.sleep(5)
    return []

def main():
    # Resume support: load existing progress if present
    if os.path.exists(OUTPUT_PATH):
        existing_df = pd.read_csv(OUTPUT_PATH)
        records = existing_df.to_dict("records")
        counts = existing_df["emotion"].value_counts().to_dict()
        print(f"Resuming -- {len(records)} emails already generated.")
    else:
        records = []
        counts = {}

    for emotion in EMOTIONS:
        already = counts.get(emotion, 0)
        remaining = TARGET_PER_EMOTION - already
        if remaining <= 0:
            print(f"{emotion}: already complete ({already}/{TARGET_PER_EMOTION})")
            continue

        print(f"\nGenerating {remaining} more emails for emotion: {emotion} (have {already}/{TARGET_PER_EMOTION})")
        generated_this_run = 0

        while generated_this_run < remaining:
            scenario = random.choice(SCENARIOS)
            batch_count = min(BATCH_SIZE, remaining - generated_this_run)
            emails = generate_batch(emotion, scenario, batch_count)

            for email_text in emails:
                records.append({"text": email_text, "emotion": emotion, "scenario": scenario})

            generated_this_run += len(emails)
            print(f"  {already + generated_this_run}/{TARGET_PER_EMOTION} done")

            df = pd.DataFrame(records)
            os.makedirs("data/processed", exist_ok=True)
            df.to_csv(OUTPUT_PATH, index=False)

            time.sleep(2)

    print(f"\nDone. Total saved: {len(records)} synthetic emails -> {OUTPUT_PATH}")

if __name__ == "__main__":
    main()