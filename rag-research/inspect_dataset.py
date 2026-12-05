

from pathlib import Path
from common.data_loader import load_documents

DATASET_PATH = Path("datasets/nq")

files = [
    "corpus.jsonl",
    "queries.jsonl",
    "qrels/test.tsv"
]

for file in files:
    path = DATASET_PATH / file
    print(f"{file}: {'FOUND' if path.exists() else 'MISSING'}")

records = load_documents(DATASET_PATH/files[0])

first_row = next(records)

print("ID :", first_row['_id'])
print("Title :", first_row['title'])
print(first_row['text'][:300])

print(first_row.keys())

for key, value in first_row.items():
    print(f"\nField: {key}")
    print(f"Type: {type(value)}")

    if isinstance(value, (str, list, dict)):
        print(f"Length: {len(value)}")
    else:
        print("Length: Not applicable")

total_documents = 0
total_characters = 0
min_length = float("inf")
max_length = 0

data_range = {
    "Empty" : 0,
    "Very short" : 0,
    "Short" : 0,
    "Medium" : 0,
    "Long" : 0,
    "Very long" : 0
}

for record in load_documents(DATASET_PATH / "corpus.jsonl"):
    total_documents += 1
    current_len = len(record["text"])
    total_characters += current_len

    min_length = min(current_len,min_length)
    max_length = max(current_len,max_length)
    if current_len == 0:
        data_range["Empty"] += 1
    elif current_len <= 200:
        data_range["Very short"] += 1
    elif current_len <= 500:
        data_range["Short"] += 1
    elif current_len <= 1000:
        data_range["Medium"] += 1
    elif current_len <= 2000:
        data_range["Long"] += 1
    else:
        data_range["Very long"] += 1

average_length = total_characters / total_documents

print("Total Documents:", total_documents)
print("Total Characters:", total_characters)
print("Average Text Length:", average_length)
print("Minimum Text Length:", min_length)
print("Maximum Text Length:", max_length)
print("Data Range:")
for category, count in data_range.items():
    print(f"  {category}: {count}")