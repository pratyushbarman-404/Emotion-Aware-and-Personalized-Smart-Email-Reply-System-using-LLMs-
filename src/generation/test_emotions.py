from generate_reply import generate_reply

test_emails = [
    ("joy", "I just got the promotion I've been working toward for two years! I'm so excited to share the news with you."),
    ("sadness", "I found out my grandmother passed away last night. I'm still processing it."),
    ("anger", "I am absolutely furious about the delay in my order. This is completely unacceptable and I want answers immediately."),
    ("fear", "I'm really worried about the medical results coming back tomorrow. I can't stop thinking about it."),
    ("disgust", "I just found out the restaurant we ate at last week failed its health inspection. I feel sick thinking about what we ate."),
    ("surprise", "I can't believe you actually showed up at my door after all these years! I had no idea you were even in the country."),
    ("neutral", "Can you send over the quarterly report by end of day Friday?"),
]

for emotion_label, email in test_emails:
    print("\n" + "="*80)
    print(f"EXPECTED EMOTION: {emotion_label}")
    result = generate_reply(email)
    print(f"DETECTED: {result['detected_emotion']}")
    if result['retrieved_examples']:
        print(f"TOP RETRIEVAL SIMILARITY: {result['retrieved_examples'][0]['similarity']:.3f}")
    else:
        print("TOP RETRIEVAL SIMILARITY: N/A (no matches above threshold)")
    print(f"GENERATED REPLY: {result['generated_reply']}")