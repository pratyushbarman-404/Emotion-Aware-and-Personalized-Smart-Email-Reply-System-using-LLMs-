import os
import random
import email

RAW_DIR = "data/raw/maildir"

def safe_path(path):
    abs_path = os.path.abspath(path)
    if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
        return "\\\\?\\" + abs_path
    return abs_path

def find_all_email_paths(root_dir):
    paths = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            paths.append(os.path.join(dirpath, fname))
    return paths

def extract_body(filepath):
    try:
        with open(safe_path(filepath), "r", encoding="latin-1") as f:
            raw = f.read()
        msg = email.message_from_string(raw)
        body = msg.get_payload()
        if isinstance(body, list):
            body = body[0].get_payload()
        return body
    except Exception as e:
        return f"ERROR: {e}"

all_paths = find_all_email_paths(RAW_DIR)
random.shuffle(all_paths)

success = 0
failed = 0
marker_found = 0

for path in all_paths[:2000]:
    body = extract_body(path)
    if body is None or (isinstance(body, str) and body.startswith("ERROR:")):
        failed += 1
        continue
    success += 1
    if "riginal" in body and "essage" in body:
        marker_found += 1

print(f"Checked 2000 files: {success} extracted successfully, {failed} failed")
print(f"Of successful extractions, {marker_found} contain the marker text")

# Print one raw successful body so we can see what it actually looks like
for path in all_paths:
    body = extract_body(path)
    if body and not str(body).startswith("ERROR:") and len(body) > 200:
        print("\n--- Sample successful extraction ---")
        print(repr(body[:500]))
        break