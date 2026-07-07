import pandas as pd
import re

INPUT_PATH = "data/processed/enron_sample.csv"
OUTPUT_PATH = "data/processed/enron_sample_clean.csv"

def strip_forwarded_headers(text):
    """Remove embedded email headers from forwarded/quoted content."""
    lines = text.split("\n")
    cleaned_lines = []
    header_pattern = re.compile(r"^(To|From|Cc|Subject|Sent|Date):", re.IGNORECASE)
    for line in lines:
        if header_pattern.match(line.strip()):
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()

def is_probably_automated(text):
    """Flag likely system-generated emails to exclude."""
    markers = ["out of office", "automatic reply", "undeliverable", "this is an automated message"]
    lower = text.lower()
    return any(m in lower for m in markers)

def main():
    df = pd.read_csv(INPUT_PATH)
    print(f"Starting with {len(df)} emails")

    df["text"] = df["text"].apply(strip_forwarded_headers)

    df = df[~df["text"].apply(is_probably_automated)]
    print(f"After removing automated emails: {len(df)}")

    df = df.drop_duplicates(subset="text")
    print(f"After removing duplicates: {len(df)}")

    df = df[df["text"].str.len() > 20]
    print(f"After removing too-short: {len(df)}")

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved cleaned data to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()