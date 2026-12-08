from itertools import islice
from transformers import AutoTokenizer

from common.data_loader import load_documents


INPUT_PATH = "datasets/nq/chunks_10k_offsets.jsonl"

NUM_CHUNKS = 2048

BATCH_SIZES = [1, 4, 8, 16, 24, 32, 64, 128]


tokenizer = AutoTokenizer.from_pretrained(
    "BAAI/bge-small-en-v1.5"
)


chunks = list(
    islice(
        load_documents(INPUT_PATH),
        NUM_CHUNKS
    )
)

texts = [chunk["text"] for chunk in chunks]


encoded = tokenizer(
    texts,
    add_special_tokens=True,
    padding=False,
    truncation=True,
    max_length=512,
    return_length=True
)

lengths = encoded["length"]


def analyze_padding(lengths, batch_size):

    actual_tokens = 0
    padded_tokens = 0

    for start in range(0, len(lengths), batch_size):

        batch = lengths[start:start + batch_size]

        max_length = max(batch)

        actual_tokens += sum(batch)

        padded_tokens += max_length * len(batch)

    padding_tokens = padded_tokens - actual_tokens

    padding_percentage = (
        padding_tokens / padded_tokens
    ) * 100

    return padding_tokens, padding_percentage


print("Chunks:", len(lengths))
print("Actual Tokens:", sum(lengths))

print("\nSequential Batching")

for batch_size in BATCH_SIZES:

    padding, percentage = analyze_padding(
        lengths,
        batch_size
    )

    print(
        f"Batch Size: {batch_size:3} | "
        f"Padding Tokens: {padding:8} | "
        f"Overhead: {percentage:.2f}%"
    )


sorted_lengths = sorted(lengths)

print("\nLength-Based Batching")

for batch_size in BATCH_SIZES:

    padding, percentage = analyze_padding(
        sorted_lengths,
        batch_size
    )

    print(
        f"Batch Size: {batch_size:3} | "
        f"Padding Tokens: {padding:8} | "
        f"Overhead: {percentage:.2f}%"
    )