import nbformat

path = "src/emotion_classifier/train_bert_emotion_classifier.ipynb"

nb = nbformat.read(path, as_version=4)

if "widgets" in nb.metadata:
    del nb.metadata["widgets"]

nbformat.write(nb, path)
print("Fixed and saved:", path)