"""
Emotion-to-Tone Rulebook v3
Builds on v2 (joy fix). Now sadness also gets concrete example
phrasing instead of just the abstract instruction to "acknowledge feelings."

Sadness showed the same pattern joy did before its fix: good content/style
support (content-sim 0.367, higher than joy's original 0.355), but a weak
tone score (3.54) -- suggesting the same generation-execution gap, not a
data gap.
"""

tone_rulebook = {
    "anger": {
        "tone": "calm, respectful, and concise",
        "instruction": "Keep the reply calm and to the point. Do not get defensive or escalate. Acknowledge the issue directly."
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
        "instruction": "Acknowledge the unexpected content and ask for clarification if needed."
    },
    "neutral": {
        "tone": "straightforward and professional",
        "instruction": "Use a standard professional tone with no emotional adjustment."
    },
}

def get_tone_instruction(emotion: str) -> str:
    """Return the tone instruction for a given Ekman emotion label."""
    if emotion not in tone_rulebook:
        raise ValueError(f"Unknown emotion: {emotion}")
    return tone_rulebook[emotion]["instruction"]