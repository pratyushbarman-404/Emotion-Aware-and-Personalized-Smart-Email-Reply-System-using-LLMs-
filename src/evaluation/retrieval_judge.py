import pandas as pd
import os
import sys
import json
import time
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

sys.path.append("src/retrieval")
from retrieve import load_index, retrieve_similar_replies

INPUT_PATH = "data/processed/eval_pairs.csv"
OUTPUT_PATH = "data/processed/retrieval_judge_results.csv"
MODEL = "llama-3.3-70b-versatile"
FALLBACK_MODEL = "llama-3.1-8b-instant"

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
retrieval_index = load_index()

def build_prompt(incoming_email, retrieved_examples):
    if retrieved_examples:
        examples_text = "\n\n".join([f"- {r['text']}" for r in retrieved_examples])
    else:
        examples_text = "(no examples retrieved)"

    return f"""An email reply system retrieved these past replies as style/content references for responding to the email below.

Incoming email:
\"\"\"{incoming_email}\"\"\"

Retrieved examples:
{examples_text}

On a scale of 1 to 5, how relevant and useful are these retrieved examples as references for replying to this specific email?
1 = not relevant at all (or no examples were retrieved)
3 = somewhat relevant
5 = highly relevant and clearly useful

Respond with ONLY a JSON object like this: {{"score": 4, "reason": "brief one-sentence reason"}}
No other text.
"""

def judge_retrieval(incoming_email, retrieved_examples, retries=2):
    prompt = build_prompt(incoming_email, retrieved_examples)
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
        incoming_email = row["incoming_email"]

        all_retrieved = retrieve_similar_replies(incoming_email, retrieval_index, top_k=5)
        retrieved = [r for r in all_retrieved if r["similarity"] >= 0.55]

        score, reason = judge_retrieval(incoming_email, retrieved)

        if score is None:
            print(f"Stopped at {len(results)} — daily limits exhausted on both models.")
            pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)
            return

        results.append({
            "incoming_email": incoming_email[:200],
            "num_retrieved": len(retrieved),
            "top_similarity": retrieved[0]["similarity"] if retrieved else None,
            "retrieval_score": score,
            "judge_reason": reason,
        })

        print(f"{len(results)}/{len(df)} - Score: {score} - Retrieved: {len(retrieved)} - {reason}")

        if len(results) % 10 == 0:
            pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\n=== SUMMARY ===")
    print(f"Total judged: {len(results_df)}")
    print(f"Average retrieval relevance score (1-5): {results_df['retrieval_score'].mean():.2f}")

    zero_retrieved = (results_df["num_retrieved"] == 0).sum()
    print(f"\nEmails with ZERO examples above threshold: {zero_retrieved} ({zero_retrieved/len(results_df)*100:.1f}%)")

    print("\nScore distribution:")
    print(results_df["retrieval_score"].value_counts().sort_index())

if __name__ == "__main__":
    main()