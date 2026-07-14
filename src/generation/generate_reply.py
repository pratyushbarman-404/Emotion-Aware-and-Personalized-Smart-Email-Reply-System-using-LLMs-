import os
import sys
from dotenv import load_dotenv
from groq import Groq
import torch
from transformers import BertTokenizer, BertForSequenceClassification

load_dotenv()

sys.path.append("src/retrieval")
sys.path.append("src/tone_rulebook")

from retrieve import load_index, retrieve_similar_replies
from tone_rulebook import get_tone_instruction

MODEL_PATH = "models/bert_emotion_model"
GROQ_MODEL = "llama-3.3-70b-versatile"
FALLBACK_MODEL = "llama-3.1-8b-instant"
EKMAN_CATEGORIES = ["joy", "sadness", "anger", "fear", "disgust", "surprise", "neutral"]

# Load everything once
print("Loading emotion classifier...")
tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
classifier = BertForSequenceClassification.from_pretrained(MODEL_PATH)
classifier.eval()

print("Loading retrieval index...")
retrieval_index = load_index()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def detect_emotion(email_text):
    inputs = tokenizer(email_text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = classifier(**inputs)
    predicted_class = torch.argmax(outputs.logits, dim=1).item()
    return EKMAN_CATEGORIES[predicted_class]


def build_prompt(incoming_email, detected_emotion, tone_instruction, retrieved_replies):
    if retrieved_replies:
        examples_text = "\n\n".join([f"- {r['text']}" for r in retrieved_replies])
        style_block = f"""Examples of how this user has written replies in the past:
{examples_text}

Pay close attention to sentence length, punctuation habits, and word choice in these examples, and mirror them closely in your reply."""
    else:
        style_block = "No strong style examples were found for this user, so write in a natural, neutral professional tone."

    prompt = f"""You are replying to the following email on behalf of the user.

Incoming email:
\"\"\"{incoming_email}\"\"\"

Detected emotion in the incoming email: {detected_emotion}
Tone guidance for the reply: {tone_instruction}

{style_block}

Write a natural, appropriately concise reply to the incoming email above. Follow the tone guidance, and match the user's style as shown above where possible. Only output the reply text, nothing else.
"""
    return prompt


def call_groq_with_fallback(prompt):
    last_error = None
    for model in [GROQ_MODEL, FALLBACK_MODEL]:
        try:
            response = groq_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            err = str(e)
            if "rate_limit_exceeded" in err or "429" in err:
                print(f"  {model} hit daily limit, trying next model...")
                last_error = e
                continue
            else:
                raise
    raise Exception(f"All models exhausted their daily limits. Last error: {last_error}")


def generate_reply(incoming_email, top_k=5, min_similarity=0.55):
    detected_emotion = detect_emotion(incoming_email)
    tone_instruction = get_tone_instruction(detected_emotion)
    all_retrieved = retrieve_similar_replies(incoming_email, retrieval_index, top_k=top_k)
    retrieved_replies = [r for r in all_retrieved if r["similarity"] >= min_similarity]

    prompt = build_prompt(incoming_email, detected_emotion, tone_instruction, retrieved_replies)

    reply = call_groq_with_fallback(prompt)

    return {
        "incoming_email": incoming_email,
        "detected_emotion": detected_emotion,
        "tone_instruction": tone_instruction,
        "retrieved_examples": retrieved_replies,
        "generated_reply": reply,
    }


if __name__ == "__main__":
    test_email = "I am absolutely furious about the delay in my order. This is completely unacceptable and I want answers immediately."

    result = generate_reply(test_email)

    print("\n=== INCOMING EMAIL ===")
    print(result["incoming_email"])
    print("\n=== DETECTED EMOTION ===")
    print(result["detected_emotion"])
    print("\n=== TONE INSTRUCTION ===")
    print(result["tone_instruction"])
    print("\n=== RETRIEVED EXAMPLES ===")
    for r in result["retrieved_examples"]:
        print(f"  - ({r['source']}, sim={r['similarity']:.3f}) {r['text'][:100]}")
    print("\n=== GENERATED REPLY ===")
    print(result["generated_reply"])