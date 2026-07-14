import os
import re
import random
import pandas as pd
import email
import quopri

RAW_DIR = "data/raw/maildir"
EXISTING_SAMPLE_PATH = "data/processed/enron_sample.csv"
OUTPUT_PATH = "data/processed/eval_pairs.csv"
SAMPLE_SIZE = 500
random.seed(7)

def safe_path(path):
    """Correct version -- builds absolute path manually to preserve
    trailing dots in Enron filenames, which os.path.abspath() strips."""
    if os.name != "nt":
        return path
    if not os.path.isabs(path):
        path = os.path.join(os.getcwd(), path)
    path = path.replace("/", "\\")
    return "\\\\?\\" + path

def extract_sender(filepath):
    match = re.search(r"maildir[\\/]+([^\\/]+)", str(filepath))
    return match.group(1) if match else None

def find_all_email_paths(root_dir):
    paths = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            paths.append(os.path.join(dirpath, fname))
    return paths

def decode_quoted_printable(text):
    try:
        return quopri.decodestring(text.encode("latin-1", errors="ignore")).decode("latin-1", errors="ignore")
    except Exception:
        return text

def clean_email_text(text):
    text = decode_quoted_printable(text)
    lines = text.split("\n")
    phone_pattern = re.compile(r"^\s*\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\s*$")
    header_pattern = re.compile(r"^(To|From|Cc|Bcc|Subject|Sent|Date):", re.IGNORECASE)
    name_date_pattern = re.compile(r"^\s*[\w][\w\s\.\'-]{1,40}\s+\d{2}/\d{2}/\d{2,4}\s+\d{1,2}:\d{2}\s*(AM|PM)?\s*$", re.IGNORECASE)
    bare_date_pattern = re.compile(r"^\s*\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}\s*(AM|PM)?\s*$", re.IGNORECASE)
    separator_pattern = re.compile(r"^[-=_]{5,}$")
    marker_pattern = re.compile(r"-{2,}\s*(Original Message|Forwarded by)\s*-{0,}", re.IGNORECASE)

    cleaned = []
    for line in lines:
        stripped = line.strip()
        if header_pattern.match(stripped):
            continue
        if name_date_pattern.match(stripped):
            continue
        if phone_pattern.match(stripped):
            continue
        if bare_date_pattern.match(stripped):
            continue
        if separator_pattern.match(stripped):
            continue
        if marker_pattern.search(stripped):
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip()

def split_reply_and_original(raw_body):
    marker_pattern = re.compile(r"-{2,}\s*Original Message\s*-{2,}", re.IGNORECASE)
    match = marker_pattern.search(raw_body)
    if not match:
        return None, None

    reply_part = raw_body[:match.start()].strip()
    original_part = raw_body[match.end():].strip()

    original_lines = original_part.split("\n")
    header_pattern = re.compile(r"^(To|From|Cc|Subject|Sent|Date):", re.IGNORECASE)
    content_start = 0
    for i, line in enumerate(original_lines):
        if not header_pattern.match(line.strip()) and line.strip() != "":
            content_start = i
            break
    original_clean = "\n".join(original_lines[content_start:]).strip()

    return reply_part, original_clean

def extract_body(filepath):
    try:
        with open(safe_path(filepath), "r", encoding="latin-1") as f:
            raw = f.read()
        msg = email.message_from_string(raw)
        body = msg.get_payload()
        if isinstance(body, list):
            body = body[0].get_payload()
        return body
    except Exception:
        return None

def main():
    print("Loading existing sample to exclude overlap...")
    existing_sample = pd.read_csv(EXISTING_SAMPLE_PATH)
    existing_paths = set(existing_sample["filepath"].tolist())
    print(f"Excluding {len(existing_paths)} already-used emails")

    print("Scanning for email pairs...")
    all_paths = find_all_email_paths(RAW_DIR)
    random.shuffle(all_paths)

    pairs = []
    checked = 0
    for path in all_paths:
        if len(pairs) >= SAMPLE_SIZE:
            break

        checked += 1
        if path in existing_paths:
            continue

        body = extract_body(path)
        if not body:
            continue

        reply, original = split_reply_and_original(body)
        if not reply or not original:
            continue

        cleaned_original = clean_email_text(original)
        cleaned_reply = clean_email_text(reply)

        if len(cleaned_original) > 30 and len(cleaned_reply) > 30:
            pairs.append({
                "incoming_email": cleaned_original[:800],
                "real_reply": cleaned_reply[:500],
                "filepath": path,
                "sender": extract_sender(path)
            })

        if checked % 5000 == 0:
            print(f"  Checked {checked} emails, found {len(pairs)} pairs so far...")

    df = pd.DataFrame(pairs)
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nExtracted {len(df)} (incoming, real reply) pairs to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()