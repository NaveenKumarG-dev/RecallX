
import json

from common.data_loader import load_documents
from common.chunker import create_chunks


INPUT_PATH = "datasets/nq/corpus.jsonl"
OUTPUT_PATH = "datasets/nq/chunks_10k_offsets.jsonl"

MAX_DOCUMENTS = 10000
BATCH_SIZE = 1000


def write_batch(batch, file):

    for chunk in batch:
        file.write(json.dumps(chunk) + "\n")

    batch.clear()


def run_chunking():

    total_documents = 0
    total_chunks = 0
    total_batches = 0

    batch = []

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

        for document in load_documents(INPUT_PATH):

            total_documents += 1

            for chunk in create_chunks(document):

                batch.append(chunk)
                total_chunks += 1

                if len(batch) >= BATCH_SIZE:

                    write_batch(batch, file)
                    total_batches += 1

            if total_documents >= MAX_DOCUMENTS:
                break

        # Flush remaining chunks
        if batch:

            write_batch(batch, file)
            total_batches += 1

    print("\nChunking Completed!")
    print("Documents:", total_documents)
    print("Total Chunks:", total_chunks)
    print("Total Batches:", total_batches)
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    run_chunking()

saved_chunks = load_documents(OUTPUT_PATH)

first_chunk = next(saved_chunks)

print("\nSaved Chunk Sample:")

print(json.dumps(first_chunk, indent=4))

saved_chunks.close()

saved_count = sum(
    1 for chunk in load_documents(OUTPUT_PATH)
)

print("Total Saved Chunks:", saved_count)