import os
import random
import pandas as pd
import email

RAW_DIR = "data/raw/maildir"
OUTPUT_PATH = "data/processed/enron_sample.csv"
SAMPLE_SIZE = 3000
random.seed(42)  # reproducible sampling

def find_all_email_paths(root_dir):
    """Walk through every employee folder and collect paths to all email files."""
    paths = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            paths.append(os.path.join(dirpath, fname))
    return paths

def safe_path(path):
    """Windows silently strips trailing dots/spaces from paths, and
    os.path.abspath()/normpath() do this too — so we build the absolute
    path manually to preserve the trailing dot in Enron filenames."""
    if os.name != "nt":
        return path
    if not os.path.isabs(path):
        path = os.path.join(os.getcwd(), path)
    path = path.replace("/", "\\")
    return "\\\\?\\" + path

def extract_email_body(filepath):
    """Parse a raw Enron email file and pull out just the body text."""
    try:
        with open(safe_path(filepath), "r", encoding="latin-1") as f:
            raw = f.read()
        msg = email.message_from_string(raw)
        body = msg.get_payload()
        if isinstance(body, list):
            body = body[0].get_payload()
        return body.strip(), None
    except Exception as e:
        return None, str(e)

def main():
    print("Scanning Enron corpus for email files...")
    all_paths = find_all_email_paths(RAW_DIR)
    print(f"Found {len(all_paths)} total email files.")

    sampled_paths = random.sample(all_paths, min(SAMPLE_SIZE, len(all_paths)))
    print(f"Sampling {len(sampled_paths)} emails...")

    records = []
    error_count = 0
    short_count = 0
    errors_seen = []

    for path in sampled_paths:
        body, error = extract_email_body(path)
        if error:
            error_count += 1
            if len(errors_seen) < 5:
                errors_seen.append((path, error))
        elif body and len(body) > 20:
            records.append({"filepath": path, "text": body[:1000]})
        else:
            short_count += 1

    print(f"Errors: {error_count}, Too short/empty: {short_count}, Valid: {len(records)}")
    if errors_seen:
        print("Sample errors seen:")
        for p, e in errors_seen:
            print(f"  {p} -> {e}")

    df = pd.DataFrame(records)
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(df)} sampled emails to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()