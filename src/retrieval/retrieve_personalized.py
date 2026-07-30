import numpy as np
from retrieve import load_index, model

def cosine_similarity(a, b):
    a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = b / np.linalg.norm(b)
    return np.dot(a_norm, b_norm)

def retrieve_similar_replies_personalized(incoming_email, index, sender_id, top_k=5, min_similarity=0.55):
    """Prioritize the specific sender's own past replies first.
    Falls back to the general pool only if they don't have enough of their own."""

    query_embedding = model.encode([incoming_email])[0]
    embeddings = np.array(index["embeddings"])
    similarities = cosine_similarity(embeddings, query_embedding)

    sender_positions = [i for i, s in enumerate(index["senders"]) if s == sender_id]

    def build_results(positions):
        results = []
        for idx in positions:
            results.append({
                "text": index["texts"][idx],
                "source": index["sources"][idx],
                "similarity": float(similarities[idx])
            })
        return results

    if sender_positions:
        sender_sims = [(i, similarities[i]) for i in sender_positions]
        sender_sims.sort(key=lambda x: x[1], reverse=True)
        top_sender = [i for i, sim in sender_sims[:top_k] if sim >= min_similarity]
    else:
        top_sender = []

    if len(top_sender) >= top_k:
        return build_results(top_sender[:top_k])

    remaining_needed = top_k - len(top_sender)
    excluded = set(top_sender)
    general_ranked = np.argsort(similarities)[::-1]
    general_fill = [i for i in general_ranked if i not in excluded and similarities[i] >= min_similarity][:remaining_needed]

    return build_results(top_sender + general_fill)


if __name__ == "__main__":
    index = load_index()
    test_email = "Hey, I'm so sorry to hear about what happened. Let me know if there's anything I can do to help."
    test_sender = index["senders"][0] if index["senders"] else None
    results = retrieve_similar_replies_personalized(test_email, index, test_sender, top_k=3)
    for r in results:
        print(f"({r['source']}, sim={r['similarity']:.3f}) {r['text'][:100]}")