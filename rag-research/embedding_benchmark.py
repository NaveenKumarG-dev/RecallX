import time
import torch

from itertools import islice

from common.data_loader import load_documents
from common.embedder import Embedder


INPUT_PATH = "datasets/nq/chunks_10k_offsets.jsonl"

NUM_CHUNKS = 2048

BATCH_SIZES = [1, 4, 8, 16, 24, 32, 64, 128]


texts = [
    chunk["text"]
    for chunk in islice(
        load_documents(INPUT_PATH),
        NUM_CHUNKS
    )
]


def benchmark(embedder, batch_size):

    # Warm-up
    embedder.embed_documents(texts[:batch_size])

    if embedder.device.type == "cuda":

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    total_embeddings = 0

    for start in range(0, len(texts), batch_size):

        batch = texts[start:start + batch_size]

        embeddings = embedder.embed_documents(batch)

        total_embeddings += embeddings.shape[0]

    if embedder.device.type == "cuda":
        torch.cuda.synchronize()

    elapsed_time = time.perf_counter() - start_time

    throughput = total_embeddings / elapsed_time

    print(f"\nBatch Size: {batch_size}")
    print(f"Total Embeddings: {total_embeddings}")
    print(f"Time: {elapsed_time:.4f} seconds")
    print(f"Throughput: {throughput:.2f} chunks/sec")

    if embedder.device.type == "cuda":

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 2)
        )

        print(f"Peak GPU Memory: {peak_memory:.2f} MiB")


if __name__ == "__main__":

    embedder = Embedder()

    print("Device:", embedder.device)
    print("Benchmark Chunks:", len(texts))

    for batch_size in BATCH_SIZES:

        for trial in range(3):

            print(f"\nTrial: {trial + 1}")

            benchmark(embedder, batch_size)