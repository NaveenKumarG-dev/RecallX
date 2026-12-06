
from transformers import AutoTokenizer
from common.data_loader import load_documents
from pathlib import Path

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

DATASET_PATH = Path("datasets/nq/corpus.jsonl")

total_documents = 0
total_tokens = 0

min_tokens = float("inf")
max_tokens = 0

length_distribution = {
    "Empty": 0,
    "Very short": 0,
    "Short": 0,
    "Medium": 0,
    "Long": 0,
    "Very long": 0
}

longest_documents = []

for record in load_documents(DATASET_PATH):

    text = record["text"]

    tokens = tokenizer.encode(
        text,
        add_special_tokens=False,
        truncation=False
    )

    token_count = len(tokens)

    total_tokens += token_count
    total_documents += 1

    min_tokens = min(min_tokens, token_count)
    max_tokens = max(max_tokens, token_count)

    # Token length distribution
    if token_count == 0:
        length_distribution["Empty"] += 1
    elif token_count <= 100:
        length_distribution["Very short"] += 1
    elif token_count <= 300:
        length_distribution["Short"] += 1
    elif token_count <= 512:
        length_distribution["Medium"] += 1
    elif token_count <= 1000:
        length_distribution["Long"] += 1
    else:
        length_distribution["Very long"] += 1

    # Store metadata for the five longest documents
    longest_documents.append({
        "_id": record["_id"],
        "title": record["title"],
        "token_count": token_count
    })

    longest_documents.sort(
        key=lambda doc: doc["token_count"],
        reverse=True
    )

    longest_documents = longest_documents[:5]

    if total_documents == 100000:
        break

print("Documents Processed:", total_documents)
print("Total Tokens:", total_tokens)
print("Average Tokens:", total_tokens / total_documents)
print("Min Tokens:", min_tokens)
print("Max Tokens:", max_tokens)

print("\nData Range:")
for category, count in length_distribution.items():
    print(f"{category}: {count}")

print("\nTop 5 Longest Documents:")

for document in longest_documents:
    print(
        f"ID: {document['_id']} | "
        f"Title: {document['title']} | "
        f"Tokens: {document['token_count']}"
    )
