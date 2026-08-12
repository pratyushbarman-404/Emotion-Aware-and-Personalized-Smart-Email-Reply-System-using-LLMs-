"""
Emotion-to-Tone Rulebook v4
Builds on v3 (joy + sadness fixes). Now testing the same concrete-example
approach on anger and surprise -- though these don't show the same
"good data, weak tone" pattern joy/sadness did, so results may differ.
"""

tone_rulebook = {
    "anger": {
        "tone": "calm, respectful, and concise",
        "instruction": "Keep the reply calm and to the point. Do not get defensive or escalate. Use grounding phrases like 'I understand your frustration,' 'I hear you, and I want to help resolve this,' or 'Let's get this sorted out for you.' Acknowledge the issue directly before moving to solutions."
    },
    "fear": {
        "tone": "reassuring and supportive",
        "instruction": "Be reassuring. Give clear next steps so the sender feels less uncertain."
    },
    "sadness": {
        "tone": "empathetic and gentle",
        "instruction": "Acknowledge how the sender feels before getting into the practical content. Use genuine, warm phrases like 'I'm so sorry to hear that,' 'That sounds really difficult,' or 'My heart goes out to you' -- not just a brief, generic acknowledgment before moving on. Let the empathy come through clearly, not just be mentioned."
    },
    "joy": {
        "tone": "warm and enthusiastic",
        "instruction": "Match the sender's energy with genuine warmth and excitement. Use enthusiastic phrasing like 'That's amazing!', 'I'm so happy for you!', or 'This is fantastic news!' rather than just politely acknowledging the good news. Let real excitement come through in your word choice, not just the content."
    },
    "disgust": {
        "tone": "measured and professional",
        "instruction": "Stay neutral and professional. Avoid sounding dismissive, since this emotion is rare in email and hard to read correctly."
    },
    "surprise": {
        "tone": "acknowledging and open",
        "instruction": "Acknowledge the unexpected content directly, using phrases like 'That's unexpected!' or 'I wasn't aware of that.' Ask a clear, specific clarifying question rather than a generic one."
    },
    "neutral": {
        "tone": "straightforward and professional",
        "instruction": "Use a standard professional tone with no emotional adjustment."
    },
}

def get_tone_instruction(emotion: str) -> str:
    if emotion not in tone_rulebook:
        raise ValueError(f"Unknown emotion: {emotion}")
    return tone_rulebook[emotion]["instruction"]