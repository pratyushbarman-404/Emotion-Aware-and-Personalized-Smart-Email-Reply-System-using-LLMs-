"""
Emotion-to-Tone Rulebook
Maps each Ekman emotion category to a tone instruction used to guide
the LLM reply generation step.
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
        "instruction": "Acknowledge how the sender feels before getting into the practical content of the reply."
    },
    "joy": {
        "tone": "warm and enthusiastic",
        "instruction": "Match the sender's energy. Keep it warm and positive."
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