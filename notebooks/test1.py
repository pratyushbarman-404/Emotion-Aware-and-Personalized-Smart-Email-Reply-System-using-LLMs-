from transformers import BertTokenizer, BertForSequenceClassification
import torch

model_path = "models/bert_emotion_model"
tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path)
model.eval()

ekman_categories = ["joy", "sadness", "anger", "fear", "disgust", "surprise", "neutral"]

def predict_emotion(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    predicted_class = torch.argmax(outputs.logits, dim=1).item()
    return ekman_categories[predicted_class]

test_email = "I am absolutely furious about the delay in my order. This is unacceptable."
print("Predicted emotion:", predict_emotion(test_email))