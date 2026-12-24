# Emotion-Aware and Personalized Smart Email Reply System using LLMs

Pratyush Barman, MSc Computer Science (Artificial Intelligence), University of Galway

This is my MSc capstone project. It reads an incoming email, works out the emotion behind it, and writes a reply in the right tone using a large language model. It also pulls in example replies from a dataset so the reply sounds more like a real person and less like a generic chatbot.

## How it works

The system runs in five steps:

1. **Emotion detection.** A BERT model (`bert-base-uncased`) that I fine-tuned on GoEmotions classifies the email into one of 7 emotions: joy, sadness, anger, fear, surprise, disgust or neutral.
2. **Tone mapping.** A tone rulebook turns the emotion into an instruction for the reply, for example "warm and supportive" for sadness.
3. **Retrieval.** I embed the email with `all-MiniLM-L6-v2` and find similar past replies from a set of 4,011 Enron and synthetic emails, using cosine similarity with a 0.55 threshold.
4. **Prompt building.** The email, the tone instruction and the retrieved examples are combined into one prompt.
5. **Generation.** Llama 3.3 70B writes the reply through the Groq API, with Llama 3.1 8B as a fallback if the main model fails.

## Results

I tested the system on 500 real email and reply pairs from the Enron dataset that were kept separate from the retrieval data.

| Metric | Score |
| --- | --- |
| Tone score (Llama judge) | 3.81 / 5 |
| Tone score (Mistral judge) | 3.79 / 5 |
| Judges within 1 point of each other | 92.4% |
| Content similarity to real replies | 0.335 |
| Style similarity to real replies | 0.197 |

### Checking the AI judge

I used an LLM to score the tone of every reply. I was worried it might be biased, since a model can rate output from its own family more kindly. So I scored all 500 replies again with Mistral Large, a completely different model. The tone scores came out almost the same (3.81 vs 3.79), so the results hold up.

For retrieval quality the two judges did not agree (2.66 vs 1.73), so I report that score as a range and not a single number.

### Fixing weak emotions

Joy and sadness had the lowest tone scores. I found the model did better with concrete example phrases than with vague instructions like "be enthusiastic", so I added those to the rulebook.

| Emotion | Before | After |
| --- | --- | --- |
| Joy | 3.14 | 4.04 |
| Sadness | 3.54 | 4.85 |
| Anger | 3.91 | 5.00 |
| Surprise | 4.04 | 4.98 |

The anger and surprise scores are probably too good to be true. The judge sees the same example phrases as the generator, so it might just be matching phrases. I've flagged this as something that needs a follow-up check.

### What didn't work

- Tuning retrieval settings and making the prompt stronger made no real difference.
- Filtering retrieval by sender barely changed style similarity (0.197 to 0.199), because most senders only have around 19 replies in the data.
- Training BERT for 20 epochs caused heavy overfitting, which confirmed that the epoch 1 checkpoint was the right one to use.

All of these point to the same problem: there isn't enough retrieval data. In 47.8% of test emails, no example passed the similarity threshold.

## Data

- **GoEmotions:** used only to train the emotion classifier.
- **Enron emails:** around 2,600 cleaned emails used for retrieval, plus 500 held-out pairs for evaluation.
- **Synthetic emails:** 1,400 replies (200 per emotion) that I generated with Llama 3.3 70B to cover casual and personal emails that Enron doesn't have. I checked around 200 of them by hand and most were good.

The cleaned datasets are on Zenodo: https://doi.org/10.5281/zenodo.22023854

## Project structure

```
src/
  emotion_classifier/   BERT training and testing
  tone_rulebook/        tone rules (v1 to v4)
  retrieval/            building the index and finding similar replies
  generation/           prompt building and reply generation
  evaluation/           metrics, LLM judges and judge agreement
  synthetic_data/       synthetic email generation
  enron_labeling/       cleaning and labelling Enron emails
data/processed/         cleaned datasets and all evaluation results
```

## How to run it

1. Clone the repo and install the requirements:
   ```
   pip install -r requirements.txt
   ```
2. Add your API keys to a `.env` file:
   ```
   GROQ_API_KEY=your_key
   MISTRAL_API_KEY=your_key
   ```
3. Train the emotion classifier with `src/emotion_classifier/train_bert_emotion_classifier.ipynb`. The trained model isn't in the repo because of its size.
4. Generate a reply:
   ```
   python src/generation/generate_reply.py
   ```

## Built with

Python, PyTorch, Hugging Face Transformers, sentence-transformers, scikit-learn, pandas, Groq API (Llama 3.3 70B), Mistral API
