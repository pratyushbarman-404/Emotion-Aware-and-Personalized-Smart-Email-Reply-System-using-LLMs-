import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

INDEX_PATH = "data/processed/retrieval_index.pkl"

model = SentenceTransformer("all-MiniLM-L6-v2")

def load_index():
    with open(INDEX_PATH, "rb") as f:
        index = pickle.load(f)
    return index

def cosine_similarity(a, b):
    a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = b / np.linalg.norm(b)
    return np.dot(a_norm, b_norm)

def retrieve_similar_replies(incoming_email, index, top_k=3):
    query_embedding = model.encode([incoming_email])[0]

    embeddings = np.array(index["embeddings"])
    similarities = cosine_similarity(embeddings, query_embedding)

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []
    for idx in top_indices:
        results.append({
            "text": index["texts"][idx],
            "source": index["sources"][idx],
            "similarity": float(similarities[idx])
        })
    return results

if __name__ == "__main__":
    index = load_index()
    print(f"Loaded index with {len(index['texts'])} entries")

    test_email = "Hey, I'm so sorry to hear about what happened. Let me know if there's anything I can do to help."

    print(f"\nQuery email: {test_email}\n")
    results = retrieve_similar_replies(test_email, index, top_k=3)

    for i, r in enumerate(results):
        print(f"--- Match {i+1} (similarity: {r['similarity']:.3f}, source: {r['source']}) ---")
        print(r["text"][:300])
        print()