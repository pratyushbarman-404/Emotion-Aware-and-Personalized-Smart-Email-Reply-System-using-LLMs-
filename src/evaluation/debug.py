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
    except Exception:
        return None

all_paths = find_all_email_paths(RAW_DIR)
random.shuffle(all_paths)

found_count = 0
checked = 0
for path in all_paths[:20000]:
    checked += 1
    body = extract_body(path)
    if body and "riginal" in body and "essage" in body:
        found_count += 1
        if found_count <= 3:
            idx = body.lower().find("riginal")
            print(f"\n--- Found in {path} ---")
            print(repr(body[max(0, idx-30):idx+60]))
    if found_count >= 5:
        break

print(f"\nChecked {checked} emails, found {found_count} containing 'riginal...essage' pattern")