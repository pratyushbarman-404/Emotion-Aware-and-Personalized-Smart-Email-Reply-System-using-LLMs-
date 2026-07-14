from generate_reply import generate_reply

test_emails = [
    ("joy", "I just got the promotion I've been working toward for two years! I'm so excited to share the news with you."),
    ("fear", "I'm really worried about the medical results coming back tomorrow. I can't stop thinking about it."),
    ("neutral", "Can you send over the quarterly report by end of day Friday?"),
    ("sadness", "I found out my grandmother passed away last night. I'm still processing it."),
]

for emotion_label, email in test_emails:
    print("\n" + "="*80)
    print(f"EXPECTED EMOTION: {emotion_label}")
    result = generate_reply(email)
    print(f"DETECTED: {result['detected_emotion']}")
    print(f"TOP RETRIEVAL SIMILARITY: {result['retrieved_examples'][0]['similarity']:.3f}")
    print(f"GENERATED REPLY: {result['generated_reply']}")