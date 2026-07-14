import pandas as pd
import re
import quopri

INPUT_PATH = "data/processed/enron_sample.csv"
OUTPUT_PATH = "data/processed/enron_sample_clean.csv"

def decode_quoted_printable(text):
    """Enron emails sometimes contain quoted-printable MIME encoding
    (=3D, =20, trailing = at line ends). Decode it back to normal text."""
    try:
        decoded = quopri.decodestring(text.encode("latin-1", errors="ignore")).decode("latin-1", errors="ignore")
        return decoded
    except Exception:
        return text

def strip_forwarded_and_headers(text):
    """Remove forwarded-message blocks, embedded headers, and reply quote markers."""
    lines = text.split("\n")
    cleaned_lines = []

    header_pattern = re.compile(r"^(To|From|Cc|Bcc|Subject|Sent|Date):", re.IGNORECASE)
    forwarded_pattern = re.compile(r"-{2,}\s*(Forwarded by|Original Message)", re.IGNORECASE)
    separator_pattern = re.compile(r"^[-=_]{5,}$")

    skip_mode = False
    for line in lines:
        stripped = line.strip()

        if forwarded_pattern.search(stripped):
            skip_mode = True
            continue

        if skip_mode:
            if header_pattern.match(stripped) or re.match(r"^\w[\w\s\.]*@?\w*\s*$", stripped) or re.match(r"^\d{2}/\d{2}/\d{4}", stripped) or stripped == "":
                continue
            else:
                skip_mode = False

        if header_pattern.match(stripped):
            continue
        if separator_pattern.match(stripped):
            continue
        if re.match(r"=+3D=*", stripped):
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()

def strip_name_date_lines(text):
    """Catch header remnants: 'Name    MM/DD/YYYY HH:MM AM/PM' on one line,
    OR a name-only line immediately followed by a date/time-only line."""
    lines = text.split("\n")
    name_date_pattern = re.compile(r"^\s*[\w][\w\s\.\'-]{1,40}\s+\d{2}/\d{2}/\d{2,4}\s+\d{1,2}:\d{2}\s*(AM|PM)?\s*$", re.IGNORECASE)
    fragment_pattern = re.compile(r"^\s*(AM|PM)?\s*-{3,}\s*$", re.IGNORECASE)
    name_only_pattern = re.compile(r"^\s*[A-Z][a-zA-Z\.\'-]+(\s+[A-Z][a-zA-Z\.\'-]+){1,3}\s*$")
    date_time_only_pattern = re.compile(r"^\s*\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}\s*(AM|PM)?\s*$", re.IGNORECASE)

    cleaned = []
    i = 0
    while i < len(lines):
        line = lines[i]

        if name_date_pattern.match(line) or fragment_pattern.match(line):
            i += 1
            continue

        # two-line case: name line immediately followed by date/time line
        if i + 1 < len(lines) and name_only_pattern.match(line.strip()) and date_time_only_pattern.match(lines[i+1].strip()):
            i += 2
            continue

        cleaned.append(line)
        i += 1

    return "\n".join(cleaned).strip()

def remove_ad_footers(text):
    """Strip common newsletter/ad footer patterns."""
    ad_markers = [
        "do you yahoo", "unsubscribe", "click here", "smartmoney.com",
        "http://www.", "https://www.", "buy the perfect", "shopping.com"
    ]
    lines = text.split("\n")
    cleaned = [line for line in lines if not any(marker in line.lower() for marker in ad_markers)]
    return "\n".join(cleaned).strip()

def is_probably_automated(text):
    markers = [
        "out of office", "automatic reply", "undeliverable", "this is an automated message",
        "hourahead hour", "parsing file", "log messages", "variance found",
        "trans_type", "schedule ----", "final schedules"
    ]
    lower = text.lower()
    return any(m in lower for m in markers)

def is_too_thin(text):
    """Catch emails with little real content, even if a signature block pads word count."""
    lines = [l for l in text.split("\n") if l.strip()]
    content_lines = [l for l in lines if len(l.split()) > 3]
    total_content_words = sum(len(l.split()) for l in content_lines)
    attachment_only = bool(re.search(r"^\s*[\w\-\. ]+\.(doc|pdf|xls|ppt|xlsx|docx)\s*$", text.strip(), re.IGNORECASE))
    return total_content_words < 12 or attachment_only

def clean_pipeline(text):
    text = decode_quoted_printable(text)
    text = strip_forwarded_and_headers(text)
    text = strip_name_date_lines(text)
    text = remove_ad_footers(text)
    return text.strip()

def main():
    df = pd.read_csv(INPUT_PATH)
    print(f"Starting with {len(df)} emails")

    df["text"] = df["text"].apply(clean_pipeline)

    df = df[~df["text"].apply(is_probably_automated)]
    print(f"After removing automated emails: {len(df)}")

    df = df[~df["text"].apply(is_too_thin)]
    print(f"After removing too-thin/attachment-only emails: {len(df)}")

    df = df.drop_duplicates(subset="text")
    print(f"After removing duplicates: {len(df)}")

    df = df[df["text"].str.len() > 30]
    print(f"After minimum length filter: {len(df)}")

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved cleaned data to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()