from transformers import BertTokenizer, BertForSequenceClassification

model_path = "models/bert_emotion_model"
tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path)

print("Model loaded successfully")
print("Number of labels:", model.config.num_labels)