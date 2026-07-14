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
    examples_text = "\n\n".join([f"- {r['text']}" for r in retrieved_replies])

    prompt = f"""You are replying to the following email on behalf of the user.

Incoming email:
\"\"\"{incoming_email}\"\"\"

Detected emotion in the incoming email: {detected_emotion}
Tone guidance for the reply: {tone_instruction}

Examples of how this user has written replies in the past (match this style and phrasing):
{examples_text}

Write a natural, appropriately concise reply to the incoming email above. Follow the tone guidance, and write in a style similar to the examples shown. Only output the reply text, nothing else.
"""
    return prompt


def generate_reply(incoming_email, top_k=3):
    detected_emotion = detect_emotion(incoming_email)
    tone_instruction = get_tone_instruction(detected_emotion)
    retrieved_replies = retrieve_similar_replies(incoming_email, retrieval_index, top_k=top_k)

    prompt = build_prompt(incoming_email, detected_emotion, tone_instruction, retrieved_replies)

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    reply = response.choices[0].message.content.strip()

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