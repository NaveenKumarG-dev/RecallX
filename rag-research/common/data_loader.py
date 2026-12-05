import json

def load_documents(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            cleaned_line = line.strip()
            if not cleaned_line:
                continue
            try:
                record = json.loads(cleaned_line)
                yield record
            except json.JSONDecodeError as e:
                print(f"Skipping malformed JSON: {e}")
                continue