import pandas as pd
import numpy as np
import os
import sys
import pickle
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sentence_transformers import SentenceTransformer

sys.path.append("src/generation")
from generate_reply import generate_reply

INPUT_PATH = "data/processed/eval_pairs.csv"
OUTPUT_PATH = "data/processed/eval_results.csv"
INDEX_PATH = "data/processed/retrieval_index.pkl"

scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
smoothie = SmoothingFunction().method4
embedder = SentenceTransformer("all-MiniLM-L6-v2")

with open(INDEX_PATH, "rb") as f:
    retrieval_index = pickle.load(f)

def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def get_sender_style_similarity(generated_text, sender):
    if sender is None:
        return None

    sender_embeddings = [
        emb for emb, s in zip(retrieval_index["embeddings"], retrieval_index["senders"])
        if s == sender
    ]
    if len(sender_embeddings) == 0:
        return None

    generated_embedding = embedder.encode([generated_text])[0]
    sims = [cosine_sim(generated_embedding, e) for e in sender_embeddings]
    return float(np.mean(sims))

def evaluate():
    df = pd.read_csv(INPUT_PATH)

    if os.path.exists(OUTPUT_PATH):
        results = pd.read_csv(OUTPUT_PATH).to_dict("records")
        done_count = len(results)
        print(f"Resuming — {done_count} already evaluated.")
    else:
        results = []
        done_count = 0

    remaining_df = df.iloc[done_count:]

    for i, row in remaining_df.iterrows():
        try:
            output = generate_reply(row["incoming_email"])
            generated = output["generated_reply"]
            reference = row["real_reply"]
            sender = row.get("sender", None)

            rouge_result = scorer.score(reference, generated)
            rougeL = rouge_result["rougeL"].fmeasure

            bleu_result = sentence_bleu([reference.split()], generated.split(), smoothing_function=smoothie)

            gen_emb = embedder.encode([generated])[0]
            ref_emb = embedder.encode([reference])[0]
            content_similarity = cosine_sim(gen_emb, ref_emb)

            style_similarity = get_sender_style_similarity(generated, sender)

            results.append({
                "incoming_email": row["incoming_email"][:200],
                "real_reply": reference[:200],
                "generated_reply": generated,
                "detected_emotion": output["detected_emotion"],
                "rougeL_f1": rougeL,
                "bleu": bleu_result,
                "content_cosine_similarity": content_similarity,
                "style_cosine_similarity": style_similarity,
            })

            style_str = f"{style_similarity:.3f}" if style_similarity is not None else "N/A"
            print(f"{len(results)}/{len(df)} - ROUGE-L: {rougeL:.3f}, BLEU: {bleu_result:.3f}, "
                  f"Content-Sim: {content_similarity:.3f}, Style-Sim: {style_str}")

            if len(results) % 10 == 0:
                pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)

        except Exception as e:
            err = str(e)
            if "rate_limit_exceeded" in err or "429" in err:
                print(f"\nHit daily rate limit after {len(results)} evaluations. Saving progress and stopping.")
                pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)
                return
            else:
                print(f"  Skipped row {i}: {e}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\n=== SUMMARY ===")
    print(f"Total evaluated: {len(results_df)}")
    print(f"Average ROUGE-L F1: {results_df['rougeL_f1'].mean():.3f}")
    print(f"Average BLEU: {results_df['bleu'].mean():.3f}")
    print(f"Average Content Cosine Similarity (vs. real reply): {results_df['content_cosine_similarity'].mean():.3f}")
    valid_style = results_df['style_cosine_similarity'].dropna()
    if len(valid_style) > 0:
        print(f"Average Style Cosine Similarity (vs. sender's other replies, n={len(valid_style)}): {valid_style.mean():.3f}")
    else:
        print("No style similarity computed (no senders had other indexed replies)")

if __name__ == "__main__":
    evaluate()